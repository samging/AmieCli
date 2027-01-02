/*
 * vektor: an interpreter for Kotlin scripts that train, ask, group and serve intent models
 * Copyright 2026 the Vektor authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at <https://www.apache.org/licenses/LICENSE-2.0>. Unless required
 * by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language
 * governing permissions and limitations under the License.
 */
package org.vektor.cli

import org.example.project.components.terminal.window.controller.console.LiveSessions
import org.example.project.components.terminal.window.controller.envBuilder.EnvPlan
import org.example.project.components.terminal.window.controller.runtime.Adapters
import org.example.project.components.terminal.window.controller.runtime.ModelServer
import org.example.project.components.terminal.window.controller.runtime.Served
import org.example.project.components.terminal.window.controller.script.HeadlessVektor
import org.example.project.components.terminal.window.controller.script.ScriptTemplates
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** A script run as main.kts: a file, a template or the code of -c */
object ScriptRun {
    /** The file's code, or a project's main.kts by its name, or a starter's or a template's by its title, when there is no such file; null with the reason on standard error */
    fun readScript(file: String): String? {
        val f = File(file)
        if (f.isFile) return f.readText()
        Projects.mainScript(file)?.let { return it.readText() }
        Starters.template(file)?.let { t -> return ScriptTemplates.code(t.id) }
        // `sessions list`, where `session list` was meant
        Commands.find(file.removeSuffix("s"))?.let { c ->
            System.err.println(Style.error("No command '$file'; it is '${c.name}'"))
            return null
        }
        System.err.println(Style.error("vektor: can't open file '$file': no such file, project, starter or template (vektor example lists the starters)"))
        return null
    }

    /** Runs [file]: a project of templates by its name, else the script [readScript] finds; null when there is none */
    fun runFile(file: String, env: String?): Int? {
        if (!File(file).isFile && ProjectTemplates.exists(file) && ProjectTemplates.ids(file).isNotEmpty()) return ProjectTemplates.run(file, env)
        return readScript(file)?.let { runCode(it, env, file) }
    }

    /** What follows the script on the command line, for the script: the system property vektor.args, one line each */
    fun passArguments(args: List<String>) {
        System.setProperty("vektor.args", args.joinToString("\n"))
    }

    /**
     * Runs [code] as main.kts, in [env] when one was asked for (its environment line rewritten, or one put at the
     * top), then waits for what it started in the background and, when it left a
     * model serving, keeps the process up until it is stopped. The exit code: 0 finished, 1 failed.
     */
    fun runCode(code: String, env: String?, name: String): Int {
        val text = if (env != null) EnvPlan.withEnv(code, env) else code
        val failure = HeadlessVektor.run(text)
        val backgroundFailed = HeadlessVektor.awaitBackground()
        Serving.waitWhileListening()
        return if (failure == null && !backgroundFailed) Vektor.EXIT_OK else Vektor.EXIT_ERROR
    }
}

/** A model left serving is what the script was for: the process stays up until it is told to stop */
object Serving {
    /** [what] is how the other terminals see this process, when it isn't known to them yet */
    fun waitWhileListening(what: String = "vektor") {
        // At the prompt the process stays up anyway, and the prompt is wanted back
        if (Repl.running || (!ModelServer.anyListening && !Adapters.anyListening)) return
        if (!LiveSessions.answering) LiveSessions.start(what)
        val stopped = CountDownLatch(1)
        Runtime.getRuntime().addShutdownHook(Thread { ModelServer.stopAll(); Adapters.closeAll(); stopped.countDown() })
        System.err.println(Style.error("Serving. Stop with Ctrl-C or SIGTERM."))
        // Told to stop the last of it from another terminal, there is nothing left to stay up for
        while (!stopped.await(500, TimeUnit.MILLISECONDS)) if (Served.stoppedByHand && !Served.anyListening) break
    }
}
