package vektor;

import org.example.project.components.terminal.initModel.JavaFixtures;
import ai.onnxruntime.OnnxTensor;
import org.vektor.api.VInterp;
import vektor.InteractionModel;
import org.junit.Test;

import java.util.List;
import java.util.Map;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;
import static vektor.Tensors.floats;
import static vektor.Tensors.getShape;
import static vektor.Tensors.tensorOf;
import static vektor.ortScopes.ortAsync;
import static vektor.ortScopes.ortClosable;
import static vektor.ortScopes.ortLimited;
import static vektor.ortScopes.ortStatic;
import static vektor.vektor.initModelBounded;
import static vektor.vektor.initModelBoundedForce;
import static vektor.vektor.openModelBounded;
import static vektor.vektor.withInterpreter;

/** withInterpreter as a Java program calls it: the block first, the interpreter's options after it */
public class WithInterpreterJavaTest {
    @Test
    public void theOptionsComeAfterTheBlock() throws Exception {
        JavaFixtures.model("wi-java");
        String plain = withInterpreter(vektor -> vektor.initModel("wi-java").predict("0.1 0.2 0.3 0.4"));
        String[] args = {"--threads", "2"};
        String given = withInterpreter(vektor -> vektor.initModel("wi-java").predict("0.1 0.2 0.3 0.4"), args);
        assertTrue(plain + " and " + given, JavaFixtures.getLabels().contains(plain) && plain.equals(given));
    }

    @Test
    public void theOtherCallsAreStaticMethods() throws Exception {
        JavaFixtures.model("wi-java-open");
        try (InteractionModel model = vektor.initModel("wi-java-open", "--threads", "2")) {
            assertTrue(JavaFixtures.getLabels().contains(model.predict("0.1 0.2 0.3 0.4")));
            assertFalse(vektor.sessions().isEmpty());
        }
        assertEquals(VInterp.amp(), vektor.amp());
    }

    @Test
    public void theBoundedCallsAreStaticMethodsToo() {
        for (org.junit.function.ThrowingRunnable call : List.<org.junit.function.ThrowingRunnable>of(
                () -> initModelBounded("wi-java-nothing"), () -> initModelBoundedForce("wi-java-nothing"),
                () -> initModelBounded(new java.io.File("nothing/there.pte")), () -> initModelBoundedForce(new java.io.File("nothing/there.pte")))) {
            org.junit.Assert.assertThrows(IllegalArgumentException.class, call);
        }
        for (org.junit.function.ThrowingRunnable call : List.<org.junit.function.ThrowingRunnable>of(() -> openModelBounded("wi-java-nothing"), () -> openModelBounded(new java.io.File("nothing/there.pte")))) {
            org.junit.Assert.assertThrows(org.example.project.components.terminal.window.controller.modelLoaders.ModelNotCheckedException.class, call);
        }
    }

    @Test
    public void theOrtBlocksAreStaticMethodsOfOrtScopes() throws Exception {
        JavaFixtures.model("wi-java-ort");
        String text = "0.1 0.2 0.3 0.4";
        String label = ortClosable(() -> vektor.initModel("wi-java-ort").predict(text));
        assertTrue(JavaFixtures.getLabels().contains(label));
        InteractionModel kept = ortStatic("wi-java-ort", () -> vektor.initModel("wi-java-ort"));
        assertEquals(label, kept.predict(text));
        assertTrue(ortScopes.print().stream().anyMatch(line -> line.startsWith("wi-java-ort: ")));
        assertEquals(1, ortScopes.free("wi-java-ort"));
        assertEquals(label, ortAsync("wi-java-ort", () -> vektor.initModel("wi-java-ort").predict(text)).await());
        assertEquals(Integer.valueOf(2), ortLimited("wi-java-two", 2, () -> 2));
    }

    @Test
    public void tensorsAreOnnxRuntimesOwn() throws Exception {
        JavaFixtures.model("wi-java-tensor");
        Map<String, OnnxTensor> out;
        try (InteractionModel model = vektor.initModel("wi-java-tensor"); OnnxTensor in = tensorOf(new float[]{0.1f, 0.2f, 0.3f, 0.4f}, 1, 4)) {
            out = model.run(Map.of("input", in));
            assertEquals("the input stays the caller's", 0.1f, floats(in)[0], 0f);
        }
        OnnxTensor scores = out.values().iterator().next();
        assertEquals("read after its model is closed", JavaFixtures.getLabels().size(), floats(scores).length);
        assertEquals(List.of(1L, (long) JavaFixtures.getLabels().size()), getShape(scores));
    }

    @Test
    public void convertModelTakesTheEnum() {
        var refused = org.junit.Assert.assertThrows(IllegalArgumentException.class, () -> withInterpreter(vektor ->
                vektor.convertModel("nothing-of-that-name", convert.PTE, null, null, "xnnpack", "float32", 128)));
        assertTrue(refused.getMessage(), refused.getMessage().contains("no model of that name"));
    }
}
