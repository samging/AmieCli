import org.example.project.components.terminal.initModelOptimized.InitModelOptimized
import org.example.project.components.terminal.initModelOptimized.Optimized
val argv = System.getProperty("vektor.args").orEmpty().split("\n"); val name = argv[0]; val repo = argv[1]
val said = mutableListOf<String>()
val t0 = System.nanoTime()
try {
    val o = InitModelOptimized.open(name, say = { println("SAY\t" + it); System.out.flush(); said += it }, from = repo)
    val session = (o as Optimized.TextOnExecuTorch).session
    val export = (System.nanoTime() - t0) / 1e9
    val q = """{"messages":[{"role":"user","content":"Name three colors."}],"temperature":0,"max_tokens":40}"""
    session.inference(q)
    val t1 = System.nanoTime()
    val answer = session.inference(q).first()
    val ms = (System.nanoTime() - t1) / 1e6
    val check = said.firstOrNull { "checked:" in it }?.substringAfter("checked: ").orEmpty()
    println("RESULT\tOK\t%.0f\t%.0f\t%s\t%s".format(export, ms, check, answer.replace(Regex("\\s+"), " ").take(120)))
    said.filter { "warning" in it }.forEach { println("SAID\t" + it) }
    session.close()
} catch (e: Throwable) {
    val why = (e.message ?: e.javaClass.simpleName).replace(Regex("\\s+"), " ")
    println("RESULT\tFAIL\t%.0f\t\t\t%s".format((System.nanoTime() - t0) / 1e9, why.take(400)))
}
