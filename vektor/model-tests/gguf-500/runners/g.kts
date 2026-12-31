import java.io.File
val name = System.getProperty("vektor.args").orEmpty().split("\n")[0]
fun say(k: String, v: Any?) = println("@@\t$k\t" + v.toString().replace(Regex("\\s+"), " ").take(500))
fun err(e: Throwable): String = generateSequence(e) { it.cause }.take(2).joinToString(" <- ") { "${it.javaClass.simpleName}: ${it.message}" }
fun ask(q: String, system: String? = null) = """{"messages":[${system?.let { """{"role":"system","content":"$it"},""" }.orEmpty()}{"role":"user","content":"$q"}],"temperature":0,"max_tokens":40}"""
val m = try { initModelOptimized(name).also { say("OPEN", "OK") } } catch (e: Throwable) { say("OPEN", "ERR " + err(e)); null }
if (m != null) {
    for ((k, q) in listOf("ASK1" to ask("What is the capital of France?"), "ASK2" to ask("Name three colors."), "SYSTEM" to ask("Say good morning.", "Answer only in French.")))
        say(k, try { val t = System.nanoTime(); val a = m.answer(q); "OK ${(System.nanoTime() - t) / 1000000} ms: $a" } catch (e: Throwable) { "ERR " + err(e) })
    say("LONG", try { val a = m.answer("Repeat after me. " + "The committee met again. ".repeat(100) + "Who met?"); "OK $a" } catch (e: Throwable) { "ERR " + err(e) })
    say("OVER", try { m.answer("word ".repeat(3000)); "ERR took more than it keeps" } catch (e: Throwable) { "OK refused: ${e.message}" })
    m.close()
}
say("END", "")
