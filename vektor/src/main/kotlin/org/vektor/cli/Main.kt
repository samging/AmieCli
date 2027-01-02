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
import org.example.project.components.terminal.window.controller.modelLoaders.Engine
import org.example.project.components.terminal.window.controller.script.HeadlessVektor
import java.io.File
import kotlin.system.exitProcess

/** `vektor`: the entry point of the interpreter; what it was asked decides the exit code, as python's does */
fun main(args: Array<String>) {
    exitProcess(Vektor.main(args.toList()))
}

object Vektor {
    const val EXIT_OK = 0
    const val EXIT_ERROR = 1
    const val EXIT_USAGE = 2

    fun main(args: List<String>): Int {
        Output.clearBelow()
        val parsed = CommandLine.parse(args)
        if (parsed is Invocation.Usage) {
            System.err.println(Style.error(parsed.problem))
            System.err.println(CommandLine.SHORT_USAGE)
            return EXIT_USAGE
        }
        if (parsed is Invocation.Help) {
            val command = parsed.command?.let(Commands::find)
            println(command?.help ?: CommandLine.USAGE)
            return EXIT_OK
        }
        if (parsed is Invocation.Version) {
            println(Banner.versionLine)
            println(Banner.LICENSE_LINE)
            return EXIT_OK
        }
        // Everything from here on reads or writes the AMP folder, so it is settled first, and every console line is ours
        Output.install(verbose = parsed.options.verbose, takeNative = true)
        AmpFolder.resolve(parsed.options.amp)
        Engine.default = Engine(parsed.options.gpu, parsed.options.threads)
        HeadlessVektor.readInputFromStandardInput()
        // The interpreter's own runs answer the others' vektor session list, as a program through the library does
        when (parsed) {
            is Invocation.Repl -> LiveSessions.start("vektor prompt")
            is Invocation.Script -> LiveSessions.start("vektor run ${File(parsed.file).name}")
            is Invocation.Code -> LiveSessions.start("vektor -c")
            else -> {}
        }
        return try {
            when (parsed) {
                is Invocation.Repl -> {
                    Repl(parsed.options).start()
                }

                is Invocation.Script -> {
                    ScriptRun.passArguments(parsed.args)
                    promptIfInteractive(
                        ScriptRun.runFile(parsed.file, parsed.options.env) ?: return EXIT_ERROR,
                        parsed.interactive,
                        parsed.options,
                    )
                }

                is Invocation.Code -> {
                    promptIfInteractive(ScriptRun.runCode(parsed.code, parsed.options.env, "-c"), parsed.interactive, parsed.options)
                }

                is Invocation.Command -> {
                    Commands.find(parsed.name)!!.run(parsed.args, parsed.options)
                }

                else -> {
                    EXIT_USAGE
                }
            }
        } finally {
            NativeOutput.release()
            HeadlessVektor.close()
        }
    }

    // -i: the prompt after the script, with what it defined gone but its models and sessions still open
    private fun promptIfInteractive(
        code: Int,
        interactive: Boolean,
        options: Options,
    ): Int = if (interactive) Repl(options, banner = false).start() else code
}
