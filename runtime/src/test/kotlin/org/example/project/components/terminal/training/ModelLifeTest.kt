package org.example.project.components.terminal.training

import org.example.project.components.terminal.window.controller.jetbrainDLBuilder.*
import org.example.project.components.terminal.window.controller.console.headlessConsole
import org.example.project.components.terminal.window.controller.metrics.*
import org.example.project.components.terminal.window.controller.models.*
import org.example.project.components.terminal.window.controller.modules.*
import org.example.project.components.terminal.window.controller.runtime.ModelSessions
import org.example.project.components.terminal.window.controller.sourceFile.DataSource
import org.example.project.getDirectory
import java.io.File
import kotlin.test.*

/** A model from its first build to its end: built, asked, fine-tuned, calibrated, rolled back, validated, renamed and destroyed */
class ModelLifeTest {
    private val name = "life-${System.nanoTime()}"
    private val said = java.util.Collections.synchronizedList(ArrayList<String>())
    private val opener = ModelSessions.opener
    private val dir get() = readModule(name)!!.first
    private val manifest get() = readModule(name)!!.second
    private val runs get() = readMetricsHistory(dir).runs

    @BeforeTest fun start() { headlessConsole = { said += it.message.orEmpty() }; ModelSessions.opener = ::HeadModel }

    @AfterTest fun stop() {
        ModelSessions.closeAll()
        ModelSessions.opener = opener
        headlessConsole = null
        listOf(name, "$name-b").forEach { if (moduleExists(it)) deleteModule(it); LabelQueue.fileFor(it).delete() }
    }

    private fun asked(text: String) = HeadModel(name).inference(text).first().substringBefore(':')

    @Test
    fun aBuildWritesTheModelItsScoresAndItsGuide() {
        val file = buildTopics(name, BuildOptions(candidates = listOf(Architecture(hidden = emptyList(), epochs = 40), Architecture(hidden = listOf(8), epochs = 40, patience = 5)), folds = 3, calibrate = true, balanceClasses = true))!!
        assertTrue(file.isFile)
        assertEquals(Topics.LABELS, manifest.labels)
        assertEquals(1, manifest.version)
        assertEquals(mapOf("greeting" to 10, "lights" to 10, "weather" to 10), manifest.dataRows)
        for ((topic, text) in listOf("lights" to "a lamp please", "weather" to "will it rain", "greeting" to "hello you")) assertEquals(topic, asked(text))
        val run = runs.single()
        assertEquals("build", run.kind)
        assertEquals(2, run.candidates.size)
        assertEquals(1, run.candidates.count { it.chosen })
        assertTrue(run.accuracy > 0.8, "${run.accuracy}")
        assertEquals(6, run.validationSize)
        assertTrue(said.any { "over 3 folds" in it } && said.any { "calibration: skipped" in it }, said.joinToString("\n"))
        val guide = guideFile(dir).readText()
        assertTrue(ModelCard.BEGIN in guide && "- weather" in guide)
        assertFalse(ModelCard.placeholder.last() in guide, "the card is written after the first run")
        assertEquals("$name", ModelBuildProgress.history.value.first().modelName)
        assertTrue(ModelBuildProgress.last!!.succeeded)
    }

    @Test
    fun dataThatCantBeLearnedFromBuildsNothing() {
        assertNull(buildClassifier(Topics.rows().take(5), name, encoder = "topics", embedder = Topics))
        assertNull(buildClassifier(Topics.rows(), name, encoder = "topics", embedder = { texts, _ -> texts.map { FloatArray(4) } }))
        assertTrue(said.any { "sees no difference" in it })
        assertFailsWith<IllegalStateException> { buildClassifier(Topics.rows(), name, encoder = "topics", embedder = { _, _ -> error("no encoder") }) }
        assertFalse(moduleExists(name))
        assertEquals(BuildPhase.FAILED, ModelBuildProgress.last!!.phase)
    }

    @Test
    fun aTestFileValidatesInsteadOfASplit() {
        val test = listOf(LabeledText("a bright lamp", "lights"), LabeledText("sun and rain", "weather"), LabeledText("play it", "music"), Topics.rows().first())
        assertNotNull(buildClassifier(Topics.rows(), name, encoder = "topics", validation = test, validationName = "test.csv", embedder = Topics))
        val run = runs.single()
        assertEquals("test.csv", run.validation)
        assertEquals(2, run.validationSize)
        assertTrue(run.warnings.any { "1 rows of test.csv also appear" in it } && run.warnings.any { "labels the training data doesn't have" in it }, run.warnings.toString())
    }

    @Test
    fun aFineTuneTeachesANewLabelAndForgetsNone() {
        val data = File(getDirectory().toString(), "$name.csv").apply { writeText("text,label\n" + Topics.rows().joinToString("\n") { "${it.text},${it.label}" }) }
        try {
            buildTopics(name, data = data.name)
            val session = ModelSessions.open(name)
            val plan = planFineTune(name, Topics.music())
            assertTrue(plan.ok, plan.problems.toString())
            assertEquals(mapOf("music" to 8), plan.newLabels)
            assertEquals(30, plan.replayRows)
            val lines = planLines(plan, "music.csv")
            assertTrue("it can start" in lines.last() && lines.any { "new label music 8" in it }, lines.toString())

            assertNotNull(fineTuneClassifier(name, Topics.music(), dataName = "music.csv", embedder = Topics))
            assertEquals(Topics.LABELS + "music", manifest.labels)
            assertEquals(2, manifest.version)
            assertEquals(listOf("music.csv"), manifest.fineTunedOn)
            assertEquals("music", asked("play that song"))
            assertEquals("weather", asked("cold rain"))
            // The session that was open answers with the new head, without a close
            assertEquals("music", session.inference("play that song").first().substringBefore(':'))
            assertFalse(session.closed)

            val versions = ModelVersions.list(name)
            assertEquals(listOf(2, 1), versions.map { it.number })
            assertTrue("fine-tune of v1" in versions.first().describe() && "(current)" in versions.first().describe())

            ModelVersions.rollback(name, 1)
            assertEquals(Topics.LABELS, manifest.labels)
            assertEquals(3, manifest.version)
            assertEquals("rollback", runs.last().kind)
            assertTrue("v1 brought back" in ModelVersions.list(name).first().describe())
            assertFailsWith<IllegalArgumentException> { ModelVersions.rollback(name, 3) }
            assertTrue("kept: v1, v2" in assertFailsWith<IllegalArgumentException> { ModelVersions.rollback(name, 9) }.message!!)
        } finally { data.delete() }
    }

    @Test
    fun aFineTuneThatCantStartSaysWhy() {
        buildTopics(name)
        val few = planFineTune(name, Topics.music(2) + LabeledText("a song", "light"))
        assertFalse(few.ok)
        assertTrue(planBlocks(few).any { "“music” has 2 rows" in it }, planBlocks(few).toString())
        assertEquals("lights", few.nearMisses["light"])
        assertTrue(planWarnings(few).any { "“light” would be a new label" in it })
        assertNull(fineTuneClassifier(name, Topics.music(2), embedder = Topics))
        assertNull(fineTuneClassifier(name, emptyList(), embedder = Topics))
        assertFalse(planFineTune("no-such-model", Topics.music()).ok)
        assertNull(fineTuneClassifier("no-such-model", Topics.music(), embedder = Topics))
        assertEquals(1, manifest.version)
    }

    @Test
    fun aCorrectionAloneIsEnoughForAFineTune() {
        buildTopics(name)
        val odd = "strange words nobody said before"
        val rows = (1..6).map { LabeledText("$odd $it", "WEATHER") }
        assertNotNull(fineTuneClassifier(name, rows, options = FineTuneOptions(epochs = 60, learningRate = 0.02, stayNear = 0.0, patience = 0, freeze = 0), embedder = Topics))
        assertEquals("weather", asked("$odd 3"))
        assertEquals(Topics.LABELS, manifest.labels)
        assertEquals("fine-tune", runs.last().kind)
        assertNotNull(runs.last().baseline)
    }

    @Test
    fun aCalibrationKeepsEveryAnswer() {
        buildTopics(name)
        val texts = Topics.rows(14).map { it.text }
        val before = texts.map(::asked)
        // One row in five labeled otherwise: the head is surer than it should be
        val rows = Topics.rows(14).mapIndexed { i, r -> if (i % 5 == 0) r.copy(label = Topics.LABELS[(Topics.LABELS.indexOf(r.label) + 1) % 3]) else r }
        assertNotNull(calibrateClassifier(name, rows, embedder = Topics))
        assertNotEquals(1.0, manifest.temperature ?: 1.0)
        assertEquals(before, texts.map(::asked))
        assertEquals("calibration", runs.last().kind)
        assertNull(calibrateClassifier(name, rows.take(3), embedder = Topics))
        assertNull(calibrateClassifier("no-such-model", rows, embedder = Topics))
    }

    @Test
    fun aValidationIsOneMoreRun() {
        buildTopics(name)
        val file = File.createTempFile("validate", ".csv").apply { writeText("text,label\na lamp,lights\nhello,greeting\nrain,lights\nsong,music\n") }
        try {
            val run = ModelValidation.validate(name, file) { HeadModel(it) to true }
            assertEquals(3, run.validationSize)
            assertEquals(2 / 3.0, run.accuracy, 1e-9)
            assertEquals("rain", run.analysis!!.mistakes.single().text)
            assertTrue(run.warnings.any { "1 rows of" in it && "music" in it })
            assertEquals(2, runs.size)
            assertNull(ModelValidation.current.value)
            assertFailsWith<IllegalArgumentException> { ModelValidation.validate("no-such-model", file) }
            file.writeText("text,label\nx,unknown\ny,unknown2\n")
            assertFailsWith<IllegalArgumentException> { ModelValidation.validate(name, file) { HeadModel(it) to true } }
        } finally { file.delete() }
    }

    @Test
    fun theReportsDrawEveryRun() {
        buildTopics(name, BuildOptions(candidates = listOf(Architecture(hidden = emptyList(), epochs = 30), Architecture(hidden = listOf(8), epochs = 30)), folds = 2))
        fineTuneClassifier(name, Topics.music(), embedder = Topics)
        said.clear()
        val report = MetricsReport.load(name).asked()
        assertEquals(2, report.runs.size)
        assertNotNull(report.f1("lights")); assertNotNull(report.precision("lights")); assertNotNull(report.recall("lights")); assertNull(report.f1("none"))
        report.print().print(listOf("lights", "none")).chart().history().confusion().mistakes().suspects().calibration().curves()
        val text = said.joinToString("\n")
        for (part in listOf("metrics '$name'", "history '$name' · 2 builds", "truth \\ pred", "mistakes '$name'", "was not cross-validated", "expected calibration error", "loss by epoch", "has no labels [none]", "before (v1"))
            assertTrue(part in text, "$part in\n$text")
        said.clear()
        MetricsReport(name, report.runs.take(1)).suspects().curves()
        assertTrue("2 folds" in said[0], said[0])
        said.clear()
        MetricsReport("nothing", null).print().chart().history().confusion().mistakes().suspects().calibration().curves()
        assertEquals(8, said.count { "no metrics stored for 'nothing'" in it })
    }

    @Test
    fun textsItIsUnsureOfAreQueuedLabeledAndGradedAgain() {
        buildTopics(name)
        val file = File.createTempFile("unsure", ".txt").apply { writeText("lamp and rain\nhello lamp\nplay a song\nrain rain\n${Topics.rows().first().text}\nplay a song\n") }
        try {
            val queue = textsToLabel(name, file, limit = 3, embedder = Topics)!!
            val rows = LabelQueue.rows(queue)
            assertEquals(3, rows.size)
            assertTrue(rows.none { it.labeled } && rows.none { it.text == "rain rain" }, rows.toString())
            assertNotNull(teach(name, "play a song", "Lights"))
            assertEquals("lights", LabelQueue.rows(queue).single { it.labeled }.label)
            assertEquals(1, queueGuesses(name, listOf(LabelQueue.Row("new one", "ignored", "lights"), LabelQueue.Row("PLAY A SONG", ""))))
            // Asked again, the labeled row stays first and its text isn't picked twice
            textsToLabel(name, file, limit = 5, embedder = Topics, strategy = PickStrategy.DIVERSE)
            assertEquals("play a song", LabelQueue.rows(queue).first().text)
            assertEquals(1, LabelQueue.rows(queue).count { it.text == "play a song" })
            assertNotNull(regradeQueue(name, Topics))
            assertTrue(LabelQueue.rows(queue).all { it.guess in Topics.LABELS && it.score.toDouble() in 0.0..1.0 })
            val lines = queueLines(name, queue.name, LabelQueue.rows(queue))
            assertTrue("1 labeled" in lines.first() && lines.size == LabelQueue.rows(queue).size + 1)
            assertNull(teach(name, " ", "x")); assertNull(teach("no-such-model", "a", "b")); assertNull(textsToLabel("no-such-model", file)); assertNull(queueGuesses("no-such-model", emptyList()))
            assertNull(textsToLabel(name, null, embedder = Topics), "nothing was asked over HTTP")
        } finally { file.delete() }
    }

    @Test
    fun aModelThatKeepsNoTextsWritesNone() {
        buildTopics(name, BuildOptions(candidates = listOf(Architecture(epochs = 20)), keepTexts = false))
        var why = ""
        assertNull(teach(name, "a private text", "lights") { why = it })
        assertTrue("doesn't keep their texts" in why)
        assertNull(textsToLabel(name, File("x")))
        assertTrue(runs.single().analysis!!.mistakes.all { it.text == null })
        assertNull(manifest.featureMean)
        assertTrue(dir.walkTopDown().filter { it.isFile && it.extension in setOf("json", "md", "csv") }.none { f -> Topics.rows().any { it.text in f.readText() } })
    }

    @Test
    fun aRenameTakesEverythingAlongAndADestroyLeavesNothing() {
        buildTopics(name)
        teach(name, "play it", "lights")
        val group = "g-$name"
        ModelGroups.create(group, listOf(name))
        assertTrue(renameModule(name, "$name-b"))
        try {
            assertFalse(moduleExists(name))
            assertEquals("# $name-b", guideFile(readModule("$name-b")!!.first).readLines().first())
            assertEquals(1, LabelQueue.rows(LabelQueue.fileFor("$name-b")).size)
            assertEquals(listOf("$name-b"), ModelGroups.find(group)!!.models)
            assertFailsWith<IllegalArgumentException> { renameModule("$name-b", "not a name") }
            assertTrue(renameModule("$name-b", "$name-b"))
            assertTrue(updateModule("$name-b") { it.copy(description = "topics") })
            assertEquals("topics", readModule("$name-b")!!.second.description)
            assertTrue(deleteModule("$name-b"))
            assertFalse(LabelQueue.fileFor("$name-b").exists())
            assertEquals(emptyList(), ModelGroups.find(group)!!.models)
            assertFalse(deleteModule("$name-b"))
        } finally { ModelGroups.delete(group) }
    }

    @Test
    fun aHeadWrittenMeanwhileIsNotOverwritten() {
        buildTopics(name)
        val started = manifest
        val bytes = File(dir, "model.onnx").readBytes()
        assertTrue("appeared meanwhile" in assertFailsWith<IllegalStateException> { writeModuleChecked(started, bytes, existed = false) }.message!!)
        writeModule(started.copy(version = 2, createdAt = "2026-01-01T00:00:00Z"), bytes)
        assertTrue("got another head meanwhile" in assertFailsWith<IllegalStateException> { writeModuleChecked(started, bytes, existed = true, startedFrom = started) }.message!!)
    }

    @Test
    fun theLabelsOfAGuideFollowOnlyWhenTheyWereItsOwn() {
        val guide = File.createTempFile("guide", ".md").apply { writeText("# x\n\n## Labels\n\n- a\n- b\n\n## More\n") }
        try {
            assertTrue(updateGuideLabels(guide, listOf("a", "b"), listOf("a", "c", "d")))
            assertEquals("# x\n\n## Labels\n\n- a\n- c\n- d\n\n## More\n", guide.readText())
            assertFalse(updateGuideLabels(guide, listOf("a", "b"), listOf("z")))
        } finally { guide.delete() }
        assertFalse(updateGuideLabels(guide, emptyList(), emptyList()))
    }
}
