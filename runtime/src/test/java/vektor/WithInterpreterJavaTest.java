package vektor;

import org.example.project.components.terminal.initMod.JavaFixtures;
import org.amie.api.VInterp;
import org.example.project.components.terminal.integrations.amiePilot.InteractionModel;
import org.junit.Test;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;
import static vektor.Vektor.*;

/** withInterpreter as a Java program calls it: the block first, the interpreter's options after it */
public class WithInterpreterJavaTest {
    @Test
    public void theOptionsComeAfterTheBlock() throws Exception {
        JavaFixtures.model("wi-java");
        String plain = withInterpreter(amie -> amie.initMod("wi-java").predict("0.1 0.2 0.3 0.4"));
        String[] args = {"--threads", "2"};
        String given = withInterpreter(amie -> amie.initMod("wi-java").predict("0.1 0.2 0.3 0.4"), args);
        assertTrue(plain + " and " + given, JavaFixtures.getLabels().contains(plain) && plain.equals(given));
    }

    @Test
    public void theOtherCallsAreStaticMethods() throws Exception {
        JavaFixtures.model("wi-java-open");
        try (InteractionModel model = withInterpreterOpen("wi-java-open", "--threads", "2")) {
            assertTrue(JavaFixtures.getLabels().contains(model.predict("0.1 0.2 0.3 0.4")));
            assertFalse(withInterpreterSessions().isEmpty());
        }
        assertEquals(VInterp.amp(), withInterpreterAmp());
    }
}
