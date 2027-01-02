package org.example.project.components.terminal.window.controller.huggingFace

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.cancelChildren
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.future.await
import kotlinx.coroutines.runInterruptible
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withTimeoutOrNull
import org.example.project.amp.ModelFolders
import org.example.project.amp.ModelSeal
import org.example.project.components.terminal.window.controller.LogLevel
import org.example.project.components.terminal.window.controller.console.logInternal
import org.example.project.components.terminal.window.controller.util.bytes
import org.example.project.util.deleteTree
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.net.URI
import java.net.URLEncoder
import java.net.http.HttpClient
import java.net.http.HttpHeaders
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.net.http.HttpTimeoutException
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.time.Duration
import java.time.Instant
import java.util.concurrent.atomic.AtomicReference

/** Where a download stands: the file coming in, its place in the list, and the bytes in so far of it and of all */
data class HfProgress(val path: String, val index: Int, val count: Int, val fileDone: Long, val fileSize: Long?, val done: Long, val total: Long) {
    val fraction: Float get() = if (total <= 0) 0f else (done.toFloat() / total).coerceIn(0f, 1f)
}

/**
 * What the app asks of the Hugging Face Hub: a repo's files, its config, a search, a download. [HfHub] asks it over
 * HTTP; a test, a mirror or a local cache can be another implementation behind the same calls.
 */
interface HuggingFaceHub {
    /** What [address] names: the repo's own id, the commit of its revision (the default branch when none was named), its files, sizes and hashes */
    suspend fun fetchRepo(address: HfModelAddress): HfRepo

    /** The repo's `config.json` read for its kind and labels; null when it has none or it can't be read now */
    suspend fun fetchConfig(repo: HfRepo): HfConfig?

    /** Models matching [text] in [format] and of [kind], the most downloaded first; [cursors] for the next page */
    suspend fun searchModels(text: String, format: HfSearchFormat, kind: HfSearchKind = HfSearchKind.ANY, cursors: Map<String, String>? = null, limit: Int = HfHub.SEARCH_LIMIT, size: HfSize? = null): HfSearchPage

    /** [pick]'s files of [repo] brought into AMP as [name], each checked against the Hub's hashes; returns the model's folder */
    suspend fun downloadModel(repo: HfRepo, pick: HfPick, name: String, folders: ModelFolders, onProgress: (HfProgress) -> Unit = {}, free: (File) -> Long = { it.usableSpace }): File
}

/**
 * The Hugging Face Hub, asked over [http]: what a repo holds ([look]) and its files brought into `AMP/models/<type>`
 * ([download]). [token] (from `HF_TOKEN`, see [HfImports.token]) goes only to [base]'s own host, never to the storage a
 * download is sent on to, and is never written to a message, a log or a file.
 *
 * A download goes to `AMP/models/imported/.incoming/<name>/`, each file first as `<path>.part`: its size is checked
 * against the Hub's before it takes its own name, and only once every file is there and `source.json` is written does the
 * folder move to `imported/<name>` in one rename. So a model folder is whole or not there, and a closed app, a lost
 * connection or a full disk leaves at most `.incoming`, which the next download of the same commit goes on from: a
 * file already in is kept, and a `.part` is resumed with a `Range` request. A big file comes in pieces over several
 * connections ([Pieces]), written in their order, so its `.part` is always the file's beginning and is resumed the same way.
 *
 * Every file is checked before it takes its name, as `hf cache verify` checks a cache: by the SHA-256 the Hub lists for
 * an LFS file, by the git blob id for any other ([HfVerify]). A file whose bytes are not those (a connection that broke
 * mid-file and resumed onto bad bytes, a disk error) is thrown away and downloaded once more from the start, then
 * refused as [HfProblem.CORRUPT]. The finished folder records each file's SHA-256 in `source.json`, and its files are
 * made read-only ([ModelSeal]), so a change to them later is noticed by `vektor hf verify`.
 */
class HfHub(private val http: HttpClient, val base: String = BASE, private val token: String? = null, private val pieces: Pieces = Pieces()) : HuggingFaceHub {
    /**
     * How a big file is asked for: the storage sends each connection a few MB a second at most, so one with [from] bytes or more
     * to come is asked in pieces of [size] over [connections] at once. At most twice as many pieces are held in memory
     */
    data class Pieces(val from: Long = 32L shl 20, val size: Int = 4 shl 20, val connections: Int = 8)


    private val host = URI(base).host

    override suspend fun fetchRepo(address: HfModelAddress): HfRepo {
        val repo = address.repo
        val infoUrl = "$base/api/models/$repo" + (address.revision?.let { "/revision/${segment(it)}" } ?: "")
        val info = HfJson.info(text(infoUrl, repo, address.revision, null))
        val tree = mutableListOf<HfFile>()
        var page: String? = "$base/api/models/${info.id}/tree/${segment(info.sha)}?recursive=true"
        var pages = 0
        while (page != null && pages++ < MAX_PAGES) {
            val (body, next) = get(page, offline = ::unreachable) { response ->
                if (!response.ok) throw failure(response.status, response.headers, info.id, info.sha, null)
                response.text() to HfJson.nextLink(response.header("Link"))
            }
            tree += HfJson.tree(body)
            page = next?.let { URI(page!!).resolve(it).toString() }
        }
        return HfRepo(info.id, info.sha, HfJson.files(info, tree), info.gated, info.private, address, info.task, tags = info.tags)
    }

    /**
     * The `config.json` of [repo] read, the shallowest when there are several, so the page can show a model's kind
     * and labels before anything is downloaded; null when the repo has none, it is too big to be one, or it can't be
     * read now (a config is a convenience, never what stops a look-up)
     */
    override suspend fun fetchConfig(repo: HfRepo): HfConfig? {
        val file = repo.files.filter { it.name == "config.json" && (it.size ?: 0) <= CONFIG_MOST }.minByOrNull { it.path.count { c -> c == '/' } } ?: return null
        val url = "$base/${repo.id}/resolve/${segment(repo.sha)}/${file.path.split('/').joinToString("/") { segment(it) }}"
        return try {
            get(url, offline = ::unreachable) { response -> if (response.ok) HfJson.config(response.text()) else null }
        } catch (e: CancellationException) {
            throw e
        } catch (e: HfException) {
            null
        }
    }

    /**
     * Models of the Hub matching [text] (blank: any) in [format], the most downloaded first: one request per tag the
     * format asks for (none for "All formats", every supported format's for "Supported only"), at once, merged. Each asks for the repos' files too (`full=true`),
     * so a format is told by the files it has, not by a tag. With [cursors] (a page's [HfSearchPage.cursors]) it is the
     * next page of each tag that has one.
     */
    override suspend fun searchModels(text: String, format: HfSearchFormat, kind: HfSearchKind, cursors: Map<String, String>?, limit: Int, size: HfSize?): HfSearchPage {
        val tags = cursors?.keys?.toList() ?: format.hubTags
        val pages = coroutineScope {
            tags.map { tag -> async { tag to searchPage(cursors?.get(tag) ?: searchUrl(text, tag, kind, limit, size)) } }.awaitAll()
        }
        return HfSearchPage(HfSearchJson.merge(pages.map { it.second.first }, format, size), pages.mapNotNull { (tag, page) -> page.second?.let { tag to it } }.toMap())
    }

    /**
     * `/api/models?search=…&filter=<tag>&pipeline_tag=<task>&sort=downloads&direction=-1&limit=…&full=true`, the task
     * only when one is asked, the filter only when [tag] is not [HfSearchFormat.NO_FILTER]
     */
    fun searchUrl(text: String, tag: String, kind: HfSearchKind = HfSearchKind.ANY, limit: Int = SEARCH_LIMIT, size: HfSize? = null): String =
        "$base/api/models?" + listOfNotNull(
            text.trim().takeIf { it.isNotEmpty() }?.let { "search=${URLEncoder.encode(it, Charsets.UTF_8)}" },
            tag.takeIf { it != HfSearchFormat.NO_FILTER }?.let { "filter=${URLEncoder.encode(it, Charsets.UTF_8)}" },
            kind.pipelineTag?.let { "pipeline_tag=${URLEncoder.encode(it, Charsets.UTF_8)}" },
            size?.let { "num_parameters=${URLEncoder.encode(it.query, Charsets.UTF_8)}" },
            "sort=downloads", "direction=-1", "limit=$limit",
        ).plus(
            // A size asks for the counts, which full=true doesn't give; what it does give is asked for by name with them
            if (size == null) listOf("full=true")
            else listOf("downloads", "likes", "pipeline_tag", "siblings", "tags", "safetensors", "gguf").map { "expand%5B%5D=$it" },
        ).joinToString("&")

    private suspend fun searchPage(url: String): Pair<List<HfSearchResult>, String?> = get(url, offline = ::unreachable) { response ->
        when {
            response.status == 429 -> throw HfException(HfProblem.SERVER, "Hugging Face is turning requests away for now, too many came; try again in a minute")
            !response.ok -> throw HfException(HfProblem.SERVER, "Hugging Face answered ${response.status} to the search; try again in a while")
        }
        HfSearchJson.results(response.text()) to HfJson.nextLink(response.header("Link"))?.let { URI(url).resolve(it).toString() }
    }

    /**
     * Brings [pick]'s files of [repo] into `AMP/models/<type>/<name>` of [folders] (a text pick's into
     * `AMP/models/text/<name>`, by file name) with a `source.json` beside them, and
     * returns that folder; [onProgress] hears how far it got, a few times a second. Failures are [HfException]s; a
     * cancel leaves `.incoming` as it is, for [ImportedList.discard] or a later download to go on from. [free] says
     * how many bytes a folder's disk has free (tests hand in their own).
     */
    override suspend fun downloadModel(
        repo: HfRepo,
        pick: HfPick,
        name: String,
        folders: ModelFolders,
        onProgress: (HfProgress) -> Unit,
        free: (File) -> Long,
    ): File {
        val target = targetOf(folders, pick, name)
        // Any model of the name in AMP, not only one of this kind: initModel finds names across kinds, so a second one would be hidden
        folders.modelDir(name)?.let { taken ->
            throw HfException(HfProblem.TAKEN, "AMP/models/${taken.parentFile.name}/$name is there already: give this one another name")
        }
        val at: (HfFile) -> String = { f -> if (pick.text) f.name else if (pick.speech) speechPath(f) else f.path }
        val staging = ImportedList.stagingOf(folders, name)
        val mark = File(staging, PENDING)
        val commit = "${repo.id}@${repo.sha}"
        disk(name) {
            // What another repo or commit left here is not this download's to go on from
            if (staging.isDirectory && (!mark.isFile || mark.readText().trim() != commit)) staging.deleteTree()
            staging.mkdirs()
            mark.writeText(commit)
        }
        val files = pick.files
        val needed = files.sumOf { f -> (f.size ?: 0) - have(staging, f, at(f)) }
        val room = free(generateSequence(staging) { it.parentFile }.first { it.exists() })
        if (needed > room) throw HfException(HfProblem.DISK, "Not enough room for $name: it needs ${bytes(needed)} more, and the disk AMP is on has ${bytes(room)} free")

        val total = files.sumOf { it.size ?: 0 }
        var before = 0L
        var last = 0L
        val digests = HashMap<String, HfDigest>()
        files.forEachIndexed { i, f ->
            fun report(fileDone: Long, force: Boolean = false) {
                val now = System.nanoTime()
                if (force || now - last > REPORT_NANOS) {
                    last = now
                    onProgress(HfProgress(f.path, i, files.size, fileDone, f.size, before + fileDone, total))
                }
            }
            digests[f.path] = fetch(repo, f, staging, name, at(f)) { report(it) }
            report(f.size ?: File(staging, at(f)).length(), force = true)
            before += f.size ?: File(staging, at(f)).length()
        }

        val source = ImportedSource(
            repo = repo.id,
            revision = repo.sha,
            format = pick.format.key,
            files = files.map { ImportedFile(at(it), File(staging, at(it)).length(), digests[it.path]?.sha256) },
            downloadedAt = Instant.now().toString(),
            task = repo.task,
            labels = labelsOf(staging, pick),
        )
        disk(name) {
            ImportedList.write(staging, source)
            mark.delete()
            target.parentFile.mkdirs()
            try {
                Files.move(staging.toPath(), target.toPath(), StandardCopyOption.ATOMIC_MOVE)
            } catch (_: AtomicMoveNotSupportedException) {
                Files.move(staging.toPath(), target.toPath())
            }
            // Only the app writes a model in AMP: its files are read-only from here on, and source.json says what they hash to
            if (!ModelSeal.seal(target)) logInternal("huggingFace: $name: this file system has no POSIX permissions, so its files are left writable; vektor hf verify $name still checks them")
        }
        return target
    }

    /**
     * [files] of [repo], by their names alone, as the folder [target], which appears whole or not at all: for a model Vektor itself
     * needs, whose files, sizes and hashes the caller knows, so the Hub isn't asked for a list. Checked, resumed and failing as
     * [downloadModel] does; what came in waits beside [target]
     */
    suspend fun downloadFiles(repo: HfRepo, files: List<HfFile>, target: File, onProgress: (HfProgress) -> Unit = {}, free: (File) -> Long = { it.usableSpace }) {
        val staging = File(target.absoluteFile.parentFile, ".incoming-${target.name}-${repo.sha.take(12)}")
        disk(target.name) { staging.mkdirs() }
        val total = files.sumOf { it.size ?: 0 }
        val needed = total - files.sumOf { have(staging, it, it.name) }
        val room = free(staging)
        if (needed > room) throw HfException(HfProblem.DISK, "Not enough room for ${target.name}: it needs ${bytes(needed)} more, and the disk of ${target.parent} has ${bytes(room)} free")
        var before = 0L
        files.forEachIndexed { i, f ->
            fetch(repo, f, staging, target.name, f.name) { onProgress(HfProgress(f.path, i, files.size, it, f.size, before + it, total)) }
            before += f.size ?: 0
        }
        disk(target.name) {
            // An empty folder, or one with some of the files: these are the ones that belong together
            target.mkdirs()
            files.reversed().forEach { Files.move(File(staging, it.name).toPath(), File(target, it.name).toPath(), StandardCopyOption.REPLACE_EXISTING) }
            staging.deleteTree()
        }
    }

    /** The labels of the `config.json` that came with [pick], the nearest to its model: what the imported model answers with */
    private fun labelsOf(staging: File, pick: HfPick): List<String> {
        if (pick.also.isNotEmpty()) return emptyList() // an encoder and decoder pair answers tokens, not labels, whatever its config.json's defaults say
        val config = pick.companions.filter { it.name == "config.json" && it.dir == HfListing.home(it) }.maxByOrNull { it.path.count { c -> c == '/' } } ?: return emptyList()
        return runCatching { HfJson.config(File(staging, config.path).readText()).labels }.getOrDefault(emptyList())
    }

    /** The bytes of [f] already in [staging]: the whole file once it has its name, else its `.part` */
    private fun have(staging: File, f: HfFile, at: String = f.path): Long {
        val done = File(staging, at)
        if (done.isFile) return done.length()
        return File(staging, at + PART).takeIf { it.isFile }?.length()?.coerceAtMost(f.size ?: Long.MAX_VALUE) ?: 0
    }

    /**
     * One file into [staging]: as `<path>.part`, resumed when one is there, checked by its size and its hash, then given
     * its name; returns what it hashes to. A file a download before left whole is checked the same way, not trusted. A
     * connection that drops is [HfProblem.OFFLINE] and keeps the part to go on from; bytes that are not the Hub's are
     * thrown away and fetched once more from the start before [HfProblem.CORRUPT]
     */
    private suspend fun fetch(repo: HfRepo, f: HfFile, staging: File, name: String, at: String, onBytes: (Long) -> Unit): HfDigest {
        val dest = File(staging, at)
        if (!dest.canonicalPath.startsWith(staging.canonicalPath + File.separator)) throw HfException(HfProblem.SERVER, "Hugging Face listed a file outside the repo, ${f.path}; nothing was written")
        val job = currentCoroutineContext()[Job]
        // Hashing a big file is long: a cancel stops it between chunks
        fun digest(file: File) = disk(name) { HfVerify.digest(file) { job?.ensureActive() } }
        if (dest.isFile && (f.size == null || dest.length() == f.size)) {
            val kept = digest(dest)
            val why = HfVerify.mismatch(f, kept) ?: return kept
            logInternal("huggingFace: ${f.path}, kept from an earlier download, is not the Hub's ($why); downloading it again", LogLevel.ERROR)
            disk(name) { dest.delete() }
        }
        val part = File(dest.path + PART)
        var tries = 0
        while (true) {
            fetchBytes(repo, f, part, name, onBytes)
            val got = digest(part)
            val why = HfVerify.mismatch(f, got)
            if (why == null) {
                disk(name) { Files.move(part.toPath(), dest.toPath(), StandardCopyOption.REPLACE_EXISTING) }
                return got
            }
            disk(name) { part.delete() }
            if (++tries >= VERIFY_TRIES) throw HfException(
                HfProblem.CORRUPT,
                "${f.path} came in corrupted $tries times ($why); it was thrown away and nothing took its name. Check the connection and the disk, then import again",
            )
            logInternal("huggingFace: ${f.path} came in corrupted ($why); it was thrown away and comes again from the start", LogLevel.ERROR)
        }
    }

    /** The bytes of [f] into [part], from where it stops when it is there; its size checked, its hash not yet */
    private suspend fun fetchBytes(repo: HfRepo, f: HfFile, part: File, name: String, onBytes: (Long) -> Unit) {
        disk(name) { part.parentFile.mkdirs() }
        if (f.size != null && part.isFile && part.length() > f.size) disk(name) { part.delete() }
        val url = "$base/${repo.id}/resolve/${segment(repo.sha)}/${f.path.split('/').joinToString("/") { segment(it) }}"
        if (f.size != null && f.size - (if (part.isFile) part.length() else 0L) >= pieces.from) {
            fetchPieces(f, f.size, url, part, name, onBytes)
            if (part.length() == f.size) return
        }
        var restarted = false
        while (true) {
            val from = if (part.isFile) part.length() else 0L
            val complete = try {
                get(url, from, offline = { brokeOff(f.path, it) }) { response ->
                    when {
                        response.status == 416 -> false
                        response.status == 206 -> { stream(response, part, append = true, name, onBytes); true }
                        response.ok -> { stream(response, part, append = false, name, onBytes); true }
                        else -> throw failure(response.status, response.headers, repo.id, repo.sha, f.path)
                    }
                }
            } catch (e: HfException) {
                throw e
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                // An outage the client reports as other than an IOException (a closed channel, a timeout of its own): the part is kept to go on from, and checked by its hash once whole
                throw HfException(HfProblem.OFFLINE, "The download of ${f.path} broke off (${e.javaClass.simpleName}${e.message?.let { ": $it" } ?: ""}); the next download goes on from where it stopped", e)
            }
            if (complete) break
            // 416: the part asked past its end. Already whole, it is kept; otherwise it starts over, once
            if (f.size != null && part.isFile && part.length() == f.size) break
            if (restarted) throw HfException(HfProblem.SERVER, "Hugging Face would not send ${f.path} from the start; try again in a while")
            restarted = true
            disk(name) { part.delete() }
        }
        val got = part.length()
        if (f.size != null && got != f.size) throw HfException(
            HfProblem.INCOMPLETE,
            "${f.path} came in at ${bytes(got)} where Hugging Face lists ${bytes(f.size)}; nothing took its name, and the next download goes on from what came",
        )
    }

    /**
     * The rest of [f] into [part] by [pieces]. It may stop short, where a server sends no ranges or a piece fails for good: what
     * came is kept, and the one connection of [fetchBytes] goes on from there, whose failure is the one that is said
     */
    private suspend fun fetchPieces(f: HfFile, size: Long, url: String, part: File, name: String, onBytes: (Long) -> Unit) {
        // Where the Hub sends a download on to, asked once: an address signed for a while, asked for again when it is refused
        val storage = AtomicReference<String>(null)
        suspend fun piece(from: Long, to: Long): ByteArray? {
            repeat(PIECE_TRIES) { attempt ->
                val known = storage.get()
                try {
                    val (status, bytes) = get(known ?: url, from, to - 1, offline = { brokeOff(f.path, it) }) { response ->
                        if (response.status == 206) storage.compareAndSet(null, response.address)
                        response.status to if (response.status == 206) response.bytes((to - from).toInt()) else null
                    }
                    if (bytes?.size?.toLong() == to - from) return bytes
                    // The whole file from its start: this server sends no ranges
                    if (status == 200) return null
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    if (attempt == PIECE_TRIES - 1) return null
                }
                storage.compareAndSet(known, null)
                delay(PIECE_PAUSE_MS * (attempt + 1))
            }
            return null
        }
        coroutineScope {
            val room = Semaphore(pieces.connections)
            val coming = ArrayDeque<Deferred<ByteArray?>>()
            var written = if (part.isFile) part.length() else 0L
            var next = written
            disk(name) { FileOutputStream(part, true) }.use { out ->
                while (written < size) {
                    while (next < size && coming.size < pieces.connections * 2) {
                        val from = next
                        val to = minOf(from + pieces.size, size)
                        coming += async { room.withPermit { piece(from, to) } }
                        next = to
                    }
                    val bytes = coming.removeFirst().await() ?: break
                    disk(name) { out.write(bytes) }
                    written += bytes.size
                    onBytes(written)
                }
            }
            coroutineContext.cancelChildren()
        }
    }

    private suspend fun stream(response: Answer, part: File, append: Boolean, name: String, onBytes: (Long) -> Unit) {
        var written = if (append && part.isFile) part.length() else 0L
        val out = disk(name) { FileOutputStream(part, append) }
        out.use {
            val buffer = ByteArray(BUFFER)
            while (true) {
                currentCoroutineContext().ensureActive()
                val n = response.read(buffer)
                if (n < 0) break
                disk(name) { out.write(buffer, 0, n) }
                written += n
                onBytes(written)
            }
        }
    }

    /** The body of an API answer, or the failure its status means */
    private suspend fun text(url: String, repo: String, revision: String?, path: String?): String = get(url, offline = ::unreachable) { response ->
        if (!response.ok) throw failure(response.status, response.headers, repo, revision, path)
        response.text()
    }

    /**
     * A GET of [start] that follows redirects itself, so the token goes only to the Hub's own host (a relative
     * redirect stays there; the storage a file is sent on to gets no token). [from] > 0 asks for the bytes from there, and
     * [to] for those up to it, itself included.
     * A connection that can't be made or breaks off is [offline]'s message.
     */
    private suspend fun <T> get(start: String, from: Long = 0, to: Long? = null, offline: (IOException) -> HfException, block: suspend (Answer) -> T): T {
        var url = start
        for (hop in 0 until MAX_REDIRECTS) {
            val asked = url
            val step: Hop<T> = try {
                if ("/api/" in asked) withTimeoutOrNull(API_TIMEOUT_MS) { hop(asked, from, to, block) } ?: throw HttpTimeoutException("no whole answer in ${API_TIMEOUT_MS / 1000} s")
                else hop(asked, from, to, block)
            } catch (e: HfException) {
                throw e
            } catch (e: CancellationException) {
                throw e
            } catch (e: IOException) {
                // A read a cancel interrupts ends as an IOException too: the cancel goes on as one
                currentCoroutineContext().ensureActive()
                throw offline(e)
            }
            when (step) {
                is Hop.Next -> url = step.url
                is Hop.Done -> return step.value
            }
        }
        throw HfException(HfProblem.SERVER, "Hugging Face sent the request round more than $MAX_REDIRECTS redirects")
    }

    /** One request of [get], its connection given back however [block] ends */
    private suspend fun <T> hop(asked: String, from: Long, to: Long?, block: suspend (Answer) -> T): Hop<T> {
        val uri = URI(asked)
        val request = HttpRequest.newBuilder(uri).header("User-Agent", USER_AGENT).apply {
            if (token != null && uri.host == host) header("Authorization", "Bearer $token")
            if (from > 0 || to != null) header("Range", "bytes=$from-${to ?: ""}")
        }.GET().build()
        val response = http.sendAsync(request, HttpResponse.BodyHandlers.ofInputStream()).await()
        return response.body().use { body ->
            val answer = Answer(response.statusCode(), response.headers(), body, asked)
            if (answer.status in 300..399 && answer.status != 304) {
                val location = answer.header("Location") ?: throw HfException(HfProblem.SERVER, "Hugging Face sent a redirect with nowhere to go")
                Hop.Next(uri.resolve(location).toString())
            } else Hop.Done(block(answer))
        }
    }

    /** What the Hub answered at [address]: the status, the headers, and the body read off the caller's thread, where a cancel ends the read */
    private class Answer(val status: Int, val headers: HttpHeaders, private val body: InputStream, val address: String) {
        val ok: Boolean get() = status in 200..299

        fun header(name: String): String? = headers.firstValue(name).orElse(null)

        suspend fun text(): String = runInterruptible(Dispatchers.IO) { body.readAllBytes() }.toString(Charsets.UTF_8)

        /** The body, of [most] bytes at the most */
        suspend fun bytes(most: Int): ByteArray = runInterruptible(Dispatchers.IO) { body.readNBytes(most) }

        /** Fills [buffer] with what has come in, waiting only for the first of it; how many bytes, -1 at the end */
        suspend fun read(buffer: ByteArray): Int = runInterruptible(Dispatchers.IO) {
            var n = body.read(buffer)
            while (n in 1 until buffer.size && body.available() > 0) n += body.read(buffer, n, buffer.size - n).coerceAtLeast(0)
            n
        }
    }

    /** Where one request of [get] got: sent on to another address, or answered */
    private sealed interface Hop<out T> {
        class Next(val url: String) : Hop<Nothing>
        class Done<T>(val value: T) : Hop<T>
    }

    /** What a status the Hub answered with means, in the app's words */
    private fun failure(status: Int, headers: HttpHeaders, repo: String, revision: String?, path: String?): HfException {
        val code = headers.firstValue("X-Error-Code").orElse(null)
        val page = "huggingface.co/$repo"
        return when (status) {
            401, 403 -> HfException(HfProblem.GATED, when {
                code == "GatedRepo" && token != null -> "$repo is gated, and HF_TOKEN's account has no access yet: accept its terms on $page, then try again"
                code == "GatedRepo" -> "$repo is gated: accept its terms on $page, then start the app with HF_TOKEN set to a token of that account"
                token != null -> "HF_TOKEN can't read $repo: it is private to another account, gated, or not there"
                else -> "$repo is private or gated, or not there: for one you can read, start the app with HF_TOKEN set to a token of your account"
            })
            404 -> HfException(HfProblem.NOT_FOUND, when {
                code == "RevisionNotFound" && revision != null -> "$repo has no revision $revision on Hugging Face"
                code == "EntryNotFound" && path != null -> "$repo has no file $path at ${revision?.take(7) ?: "its last commit"}"
                path != null -> "Hugging Face has no $path in $repo"
                else -> "Hugging Face has no model $repo; check the spelling, owner/name"
            })
            429 -> HfException(HfProblem.SERVER, "Hugging Face is turning requests away for now, too many came; try again in a minute")
            in 500..599 -> HfException(HfProblem.SERVER, "Hugging Face answered $status for $repo; try again in a while")
            else -> HfException(HfProblem.SERVER, "Hugging Face answered $status for ${path ?: repo}")
        }
    }

    private fun unreachable(e: IOException) = HfException(HfProblem.OFFLINE, "Hugging Face can't be reached: check the connection and try again (${why(e)})", e)

    private fun brokeOff(path: String, e: IOException) = HfException(HfProblem.OFFLINE, "The download of $path broke off (${why(e)}); the next download goes on from where it stopped", e)

    private fun why(e: IOException) = e.javaClass.simpleName + (e.message?.takeIf { it.isNotBlank() }?.let { ": $it" } ?: "")

    /** A file operation of the download, its failure said as one: a full disk, a folder that can't be written */
    private inline fun <T> disk(name: String, block: () -> T): T = try {
        block()
    } catch (e: IOException) {
        throw HfException(HfProblem.DISK, "$name could not be written in AMP/models: ${e.message ?: e.javaClass.simpleName}", e)
    } catch (e: SecurityException) {
        throw HfException(HfProblem.DISK, "$name could not be written in AMP/models: ${e.message ?: e.javaClass.simpleName}", e)
    }

    companion object {
        /** Where [pick] lands as [name]: a text model in `AMP/models/text`, a voice in `AMP/models/speech`, anything else in `AMP/models/<its type>` */
        fun targetOf(folders: ModelFolders, pick: HfPick, name: String): File = File(if (pick.text) folders.text else if (pick.speech) folders.speech else folders.typeDir(typeOf(pick)), name)

        /** "AMP/models/text/qwen3" or "AMP/models/onnx/bert": the folder [targetOf] names, as the log and notices say it */
        fun ampPath(pick: HfPick, name: String): String = "AMP/models/${if (pick.text) "text" else if (pick.speech) "speech" else typeOf(pick).folder}/$name"

        /** The type folder of what [pick] downloads; a format of no type of its own goes with ONNX's neighbours by its key */
        fun typeOf(pick: HfPick): ModelFolders.ModelType = ModelFolders.ModelType.ofWord(pick.format.key) ?: ModelFolders.ModelType.ONNX

        /** A voice's file in its folder: by name, but a file of `espeak-ng-data/` or `voices/` keeps its place in that folder */
        fun speechPath(f: HfFile): String {
            val parts = f.path.split('/')
            val at = parts.indexOfFirst { it in HfListing.COMPANION_DIRS }
            return if (at >= 0) parts.drop(at).joinToString("/") else f.name
        }

        const val BASE = "https://huggingface.co"
        /** The suffix of a file still coming in; it takes its own name only once its size checks */
        const val PART = ".part"
        /** In the staging folder while a download is under way: the repo and commit it is of */
        const val PENDING = ".pending"
        private const val USER_AGENT = "Vektor"
        private const val BUFFER = 64 * 1024
        private const val MAX_REDIRECTS = 10
        private const val MAX_PAGES = 100
        private const val API_TIMEOUT_MS = 30_000L
        private const val REPORT_NANOS = 100_000_000L
        /** How many times a file whose bytes are not the Hub's is downloaded before the import gives up */
        private const val VERIFY_TRIES = 2
        /** How many times a piece of a file is asked for, and the pause before the second, longer each time */
        private const val PIECE_TRIES = 4
        private const val PIECE_PAUSE_MS = 500L
        const val SEARCH_LIMIT = 20
        /** A `config.json` bigger than this is not read for its labels */
        private const val CONFIG_MOST = 1L shl 20

        /** The JDK's client for the Hub: no redirects of its own (see [get]), no limit on how long a big file takes */
        fun client(): HttpClient = HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1)
            .followRedirects(HttpClient.Redirect.NEVER).connectTimeout(Duration.ofSeconds(15)).build()

        /** A path segment as a URL holds it: `refs/pr/1` as `refs%2Fpr%2F1`, a space as `%20` */
        fun segment(text: String): String = URLEncoder.encode(text, Charsets.UTF_8).replace("+", "%20")
    }
}
