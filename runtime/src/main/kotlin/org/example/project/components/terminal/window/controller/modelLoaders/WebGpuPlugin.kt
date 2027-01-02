package org.example.project.components.terminal.window.controller.modelLoaders

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtEpDevice
import org.example.project.components.terminal.window.controller.console.logInfo
import org.example.project.components.terminal.window.controller.export.ScriptExporter
import org.example.project.getDirectory
import java.io.File
import java.io.IOException
import java.net.URI
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.time.Duration
import java.util.zip.ZipFile

/**
 * ONNX Runtime's GPU for Linux (Vulkan) and Windows (Direct3D 12). Its Java library has WebGPU built in on a Mac alone; for
 * the others Microsoft gives the same provider as a plugin, which is in no Maven repository but in a Python package, a zip
 * with the library in it. The first model opened with `--gpu` downloads it, in the version and with the checksum
 * written here, into `AMP/cache/ort/`; a machine without a network is given the library with `-Dvektor.webgpu.lib=<file>`.
 */
internal object WebGpuPlugin {
    const val VERSION = "0.6.0"
    const val PROVIDER = "WebGpuExecutionProvider"
    private const val PROPERTY = "vektor.webgpu.lib"
    private const val LIBRARY = "library_path"
    private const val FOLDER = "onnxruntime_ep_webgpu/"

    internal data class Wheel(val url: String, val sha256: String, val megabytes: Int, val library: String)

    /** By the platforms ONNX Runtime's jar names */
    internal val wheels = mapOf(
        "linux-aarch64" to Wheel(
            "https://files.pythonhosted.org/packages/0b/03/9386f307447c5805774f8a870bd1eb0e853db0848a3213d419e17f6f113c/onnxruntime_ep_webgpu-0.6.0-py3-none-manylinux_2_28_aarch64.whl",
            "974d8d2cdc280bdb962ef19a306e5bd98ed17bfdfd40c8f540010fb48283740a", 6, "libonnxruntime_providers_webgpu.so",
        ),
        "linux-x64" to Wheel(
            "https://files.pythonhosted.org/packages/98/57/656e7b4071d754674fc9f749bcd9dc0229efc685b084ca71932a34d7cad4/onnxruntime_ep_webgpu-0.6.0-py3-none-manylinux_2_28_x86_64.whl",
            "791d991f2779ae23cdd273d4689413e798080cfa4b736012ec53da8cd14a7c79", 7, "libonnxruntime_providers_webgpu.so",
        ),
        "win-x64" to Wheel(
            "https://files.pythonhosted.org/packages/0e/12/25312b2220bdf969a6cdc937e0faad9d6456cadbd602e88bced36f1011af/onnxruntime_ep_webgpu-0.6.0-py3-none-win_amd64.whl",
            "00853e242f74f4b9072e1620bce9222547c2f988265eb674b5749680c8d62fb9", 18, "onnxruntime_providers_webgpu.dll",
        ),
    )

    /** The library the user gave, which is then taken on a Mac too; null when none */
    internal val given: File? get() = System.getProperty(PROPERTY)?.takeIf { it.isNotBlank() }?.let(::File)

    private var loaded: File? = null

    /** The GPU as the plugin sees it, which is loaded first when it isn't yet; throws with the reason when there is none */
    @Synchronized
    fun device(env: OrtEnvironment): OrtEpDevice {
        // Once loaded it stays so, for the life of the process
        val library = loaded ?: (given?.also { check(it.isFile) { "-D$PROPERTY names $it, which isn't there" } } ?: fetched()).also {
            env.registerExecutionProviderLibrary("vektor-webgpu", it.absolutePath)
            loaded = it
        }
        // The one built in on a Mac comes from no library
        return checkNotNull(env.epDevices.firstOrNull { it.epName == PROVIDER && LIBRARY in it.epMetadata }) { "$library finds no GPU on this machine" }
    }

    /** What [error], of a model that didn't open, leaves out: on Linux the provider only says that it found no adapter when there is no Vulkan */
    internal fun hint(error: String?, platform: String = OrtNativeCache.platform()): String =
        if (platform.startsWith("linux") && "WebGpuContext" in error.orEmpty())
            " The graphics card's Vulkan driver or its loader, libvulkan.so.1, may be missing (Debian and Ubuntu: apt install libvulkan1 mesa-vulkan-drivers, or NVIDIA's own driver)."
        else ""

    /** The library in [root], downloaded into it when it isn't there */
    internal fun fetched(
        root: File = File(getDirectory().toString(), "cache/ort"), platform: String = OrtNativeCache.platform(),
        wheel: Wheel? = wheels[platform], say: (String) -> Unit = { logInfo(it, "gpu") },
    ): File {
        checkNotNull(wheel) { "ONNX Runtime has no GPU support for $platform" }
        val folder = File(root, "webgpu-$VERSION-$platform")
        val library = File(folder, wheel.library)
        if (library.isFile) return library
        root.mkdirs()
        say("--gpu: the first use on this machine downloads ONNX Runtime's WebGPU $VERSION, about ${wheel.megabytes} MB")
        // Beside where it goes, so that the folder appears whole or not at all, whoever else downloads it at the same moment
        val work = Files.createTempDirectory(root.toPath(), "webgpu-").toFile()
        try {
            val zip = File(work, "wheel.zip")
            download(wheel.url, zip)
            val sum = ScriptExporter.sha256(zip)
            check(sum == wheel.sha256) { "the download of ${wheel.url} isn't the file expected (SHA-256 $sum)" }
            val unpacked = File(work, "unpacked")
            unpack(zip, unpacked)
            check(File(unpacked, wheel.library).isFile) { "${wheel.url} holds no ${wheel.library}" }
            runCatching { Files.move(unpacked.toPath(), folder.toPath(), StandardCopyOption.ATOMIC_MOVE) }.onFailure { if (!library.isFile) throw it }
        } finally {
            work.deleteRecursively()
        }
        return library
    }

    private fun download(url: String, to: File) {
        val why = "--gpu needs it once; without a network, give the library with -D$PROPERTY=<file>"
        val response = try {
            HttpClient.newBuilder().followRedirects(HttpClient.Redirect.NORMAL).connectTimeout(Duration.ofSeconds(20)).build().use { http ->
                http.send(HttpRequest.newBuilder(URI.create(url)).timeout(Duration.ofMinutes(10)).GET().build(), HttpResponse.BodyHandlers.ofFile(to.toPath()))
            }
        } catch (e: IOException) {
            throw IOException("$url can't be downloaded (${e.message ?: e.javaClass.simpleName}). $why", e)
        }
        if (response.statusCode() != 200) throw IOException("$url answered ${response.statusCode()}. $why")
    }

    /** The provider's own files without the folder they are in, and its licenses beside them */
    private fun unpack(zip: File, to: File) = ZipFile(zip).use { files ->
        for (entry in files.entries()) {
            if (entry.isDirectory) continue
            val path = when {
                entry.name.startsWith(FOLDER) -> entry.name.removePrefix(FOLDER)
                "/licenses/" in entry.name -> "licenses/" + entry.name.substringAfterLast('/')
                else -> continue
            }
            val file = File(to, path)
            check(file.canonicalFile.startsWith(to.canonicalFile)) { "${entry.name} leads out of its folder" }
            file.parentFile.mkdirs()
            files.getInputStream(entry).use { Files.copy(it, file.toPath()) }
        }
    }
}
