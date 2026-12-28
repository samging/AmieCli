package vektor;

import org.example.project.components.terminal.initMod.JavaFixtures;
import org.junit.Test;

import static org.junit.Assert.assertTrue;
import static vektor.Vektor.withInterpreter;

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
}
