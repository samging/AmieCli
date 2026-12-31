package org.vektor.api;

import org.example.project.components.terminal.initModel.JavaFixtures;
import vektor.InteractionModel;
import org.junit.Test;

import java.io.File;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/** The library API as a Java project calls it: a model of the AMP folder opened, asked and closed */
public class VInterpJavaTest {
    @Test
    public void aJavaProgramOpensAsksAndClosesAModel() throws Exception {
        File amp = VInterp.amp();
        assertEquals("the tests' own AMP folder (VEKTOR_AMP_DIR)", new File(System.getenv("VEKTOR_AMP_DIR").replace("{worker}", System.getProperty("org.gradle.test.worker"))).getAbsoluteFile(), amp.getAbsoluteFile());
        JavaFixtures.model("java-api");
        try (InteractionModel m = VInterp.initModel("java-api")) {
            String label = m.predict("0.1 0.2 0.3 0.4");
            assertTrue(label + " is one of its labels", JavaFixtures.getLabels().contains(label));
            assertEquals(4L, (long) m.getInputs().get(0).getShape().get(1));
        }
    }

    @Test
    public void aRunBlockHasTheWholeApiAndClosesWhatItOpened() throws Exception {
        JavaFixtures.model("java-run");
        String label = VInterp.run("java-run", vektor -> {
            InteractionModel m = vektor.initModel("java-run");
            assertTrue("open during the block, in its scope: " + VInterp.sessions(), VInterp.sessions().stream().anyMatch(s -> s.endsWith("closable library:java-run")));
            assertTrue("the interpreter's other calls are there", vektor.hasModel("java-run"));
            return m.predict("0.1 0.2 0.3 0.4");
        });
        assertTrue(label + " is one of its labels", JavaFixtures.getLabels().contains(label));
        assertTrue("closed when the block ended: " + VInterp.sessions(), VInterp.sessions().stream().noneMatch(s -> s.contains("library:java-run")));
    }

    @Test(expected = IllegalStateException.class)
    public void anotherAmpFolderOnceOneIsInUseIsRefused() {
        VInterp.amp();
        VInterp.useAmp(new File("/somewhere/else/AMP"));
    }
}
