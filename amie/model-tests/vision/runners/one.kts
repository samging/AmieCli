import java.io.File
import java.nio.*
import org.example.project.components.terminal.integrations.amiePilot.Tensor
import org.example.project.components.terminal.integrations.amiePilot.InteractionModel
import org.example.project.components.terminal.window.controller.modelLoaders.imported.Preprocessor
val argv = System.getProperty("amie.args").orEmpty().split("\n")
val name = argv[0]; val dir = File(argv[1]); val photos = argv[2].split(","); val mode = argv[3]
fun say(k: String, v: Any?) = println("@@\t$k\t" + v.toString().replace(Regex("\\s+"), " ").take(420))
fun err(e: Throwable) = "ERR " + e.javaClass.simpleName + ": " + e.message
class Row(val kind: String, val photo: Int, val name: String, val type: String, val shape: LongArray, val file: File, val image: Boolean)
val rows = File(dir, "manifest.tsv").readLines().filter { it.isNotBlank() }.map { l -> l.split("\t").let { Row(it[0], it[1].toInt(), it[2], it[3], it[4].split(",").filter { s -> s.isNotEmpty() }.map { s -> s.toLong() }.toLongArray(), File(dir, it[5]), it[6] == "1") } }
fun floats(f: File) = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().let { b -> FloatArray(b.remaining()).also { b.get(it) } }
fun longs(f: File) = ByteBuffer.wrap(f.readBytes()).order(ByteOrder.LITTLE_ENDIAN).asLongBuffer().let { b -> LongArray(b.remaining()).also { b.get(it) } }
fun feeds(k: Int): Map<String, Any> = rows.filter { it.kind == "IN" && it.photo == k }.associate { r -> r.name to (if (r.type == "f") Tensor.of(floats(r.file), *r.shape) else Tensor.of(longs(r.file), *r.shape)) as Any }
fun numbers(t: Tensor): FloatArray? = when (val d = t.data) { is FloatArray -> d; is DoubleArray -> FloatArray(d.size) { d[it].toFloat() }; is LongArray -> FloatArray(d.size) { d[it].toFloat() }; is IntArray -> FloatArray(d.size) { d[it].toFloat() }; else -> null }
fun cosine(a: FloatArray, b: FloatArray): Double { var x = 0.0; var y = 0.0; var z = 0.0; for (i in a.indices) { x += a[i].toDouble() * b[i]; y += a[i].toDouble() * a[i]; z += b[i].toDouble() * b[i] }; return if (y == 0.0 && z == 0.0) 1.0 else x / Math.sqrt(y * z) }
fun best(a: FloatArray): Int { var b = 0; for (i in a.indices) if (a[i] > a[b]) b = i; return b }
// Every output against Python's: the lowest cosine; the top class when the first output is [1, classes]
fun compare(out: Map<String, Tensor>, k: Int): String {
    val want = rows.filter { it.kind == "OUT" && it.photo == k }; val got = out.values.toList(); var low = 1.0; var note = ""
    want.forEachIndexed { i, r -> val g = out[r.name] ?: got.getOrNull(i); val a = g?.let(::numbers); val b = floats(r.file)
        if (a == null || a.size != b.size) note += " ${r.name}:size ${a?.size}/${b.size}" else low = minOf(low, cosine(a, b)) }
    val first = want.first(); val cls = first.shape.size == 2 && first.shape[1] > 1
    val top = if (cls) numbers(got[0])?.let { "top ${best(it)}/${best(floats(first.file))}" } ?: "" else ""
    return "cos %.5f %s%s".format(low, top, note)
}
val n = photos.size
if (mode == "ort") {
    val m = try { initMod(name) } catch (e: Throwable) { say("INITMOD", err(e)); null }
    if (m != null) {
        say("INITMOD", "OK " + m.inputs.joinToString() + " -> " + m.outputs.joinToString())
        say("INFER", try { "OK " + m.inference(photos[0]).take(3) } catch (e: Throwable) { err(e) })
        for (k in 0 until n) say("RUN$k", try { val t = System.nanoTime(); val o = m.run(feeds(k)); "OK " + compare(o, k) + " ${(System.nanoTime() - t) / 1000000}ms" } catch (e: Throwable) { err(e) })
        // amie's own preprocessing of the same photo, as encode() would use it, given to the same model
        val home = File(argv[4]); val prep = Preprocessor.of(listOf(home))
        if (prep != null) for (k in 0 until n) say("PREP$k", try {
            val ref = rows.first { it.kind == "IN" && it.photo == k && it.image }; val mine = prep.image(File(photos[k])); val v = numbers(mine)!!; val w = floats(ref.file)
            val same = mine.shape == ref.shape.toList()
            val d = if (same) { var s = 0.0; for (i in v.indices) s += Math.abs(v[i] - w[i]); "mad %.4f".format(s / v.size) } else "shape ${mine.shape} wanted ${ref.shape.toList()}"
            val o = runCatching { m.run(feeds(k) + mapOf(ref.name to mine)) }
            "OK $d " + o.fold({ compare(it, k) }, { err(it) })
        } catch (e: Throwable) { err(e) })
        m.close()
    }
} else {
    val img = rows.first { it.kind == "IN" && it.image }
    fun optim(tag: String, open: () -> InteractionModel) {
        val t = System.nanoTime()
        val o = try { open() } catch (e: Throwable) { say(tag, err(e)); return }
        val rt = (o.getStatus() as? Map<*, *>)?.get("runtime")
        say(tag, (if (rt == "executorch") "EXECUTORCH " else "FALLBACK ") + "%.0fs ".format((System.nanoTime() - t) / 1e9) + o.inputs.joinToString())
        if (rt == "executorch") {
            say(tag + "-INFER", try { "OK " + o.inference(photos[0]).take(3) } catch (e: Throwable) { err(e) })
            for (k in 0 until n) say(tag + "-RUN$k", try {
                val f = feeds(k); val names = o.inputs.map { it.name }; val by = if (f.size == 1) mapOf(names[0] to f.values.first()) else f
                val s = System.nanoTime(); val r = o.run(by); "OK " + compare(r, k) + " ${(System.nanoTime() - s) / 1000000}ms" } catch (e: Throwable) { err(e) })
        }
        o.close()
    }
    if (mode == "optim") optim("OPTIM") { initModOptim(name) } else optim("SHAPED") { initModOptim(name, inputShape = img.shape) }
}
