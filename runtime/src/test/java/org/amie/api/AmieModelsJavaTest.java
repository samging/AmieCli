package org.amie.api;

import org.example.project.components.terminal.initMod.JavaFixtures;
import org.example.project.components.terminal.integrations.amiePilot.InteractionModel;
import org.junit.Test;

import java.io.File;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

/** The library API as a Java project calls it: a model of the AMP folder opened, asked and closed */
public class AmieModelsJavaTest {
    @Test
    public void aJavaProgramOpensAsksAndClosesAModel() throws Exception {
        File amp = AmieModels.amp();
        assertEquals("the tests' own AMP folder (AMIE_AMP_DIR)", new File(System.getenv("AMIE_AMP_DIR")).getAbsoluteFile(), amp.getAbsoluteFile());
        JavaFixtures.model("java-api");
        try (InteractionModel m = AmieModels.open("java-api")) {
            String label = m.predict("0.1 0.2 0.3 0.4");
            assertTrue(label + " is one of its labels", JavaFixtures.getLabels().contains(label));
            assertEquals(4L, (long) m.getInputs().get(0).getShape().get(1));
        }
    }

    @Test(expected = IllegalStateException.class)
    public void anotherAmpFolderOnceOneIsInUseIsRefused() {
        AmieModels.amp();
        AmieModels.useAmp(new File("/somewhere/else/AMP"));
    }
}
