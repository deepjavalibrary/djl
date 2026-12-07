/*
 * Copyright 2021 Amazon.com, Inc. or its affiliates. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License"). You may not use this file except in compliance
 * with the License. A copy of the License is located at
 *
 * http://aws.amazon.com/apache2.0/
 *
 * or in the "license" file accompanying this file. This file is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES
 * OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions
 * and limitations under the License.
 */
package ai.djl.pytorch.integration;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ModelException;
import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.types.Shape;
import ai.djl.pytorch.engine.PtSymbolBlock;
import ai.djl.pytorch.jni.JniUtils;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.testing.Assertions;
import ai.djl.testing.TestRequirements;
import ai.djl.training.util.ProgressBar;
import ai.djl.translate.NoopTranslator;
import ai.djl.translate.TranslateException;

import org.testng.Assert;
import org.testng.annotations.Test;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

public class PtModelTest {

    @Test
    public void testLoadFromStream() throws IOException, TranslateException, ModelException {
        TestRequirements.notMacX86();

        Criteria<NDList, NDList> criteria =
                Criteria.builder()
                        .setTypes(NDList.class, NDList.class)
                        .optModelUrls("djl://ai.djl.pytorch/resnet/0.0.1/traced_resnet18")
                        .optProgress(new ProgressBar())
                        .build();
        try (ZooModel<NDList, NDList> zooModel = criteria.loadModel()) {
            Path modelFile = zooModel.getModelPath().resolve("traced_resnet18.pt");
            // This model only support CPU
            try (Model model = Model.newInstance("test model", Device.cpu())) {
                model.load(Files.newInputStream(modelFile));
                try (Predictor<NDList, NDList> predictor =
                        model.newPredictor(new NoopTranslator())) {
                    NDArray array = model.getNDManager().ones(new Shape(1, 3, 224, 224));
                    NDArray result = predictor.predict(new NDList(array)).singletonOrThrow();
                    Assert.assertEquals(result.getShape(), new Shape(1, 1000));
                }
            }

            String softMax = zooModel.getProperty("applySoftmax");
            Assert.assertEquals(softMax, "true");
            String value = zooModel.getProperty("something", "N/A");
            Assert.assertEquals(value, "N/A");
        }
    }

    /**
     * Verifies opt-in TorchScript {@code freeze} and {@code optimizeForInference} load options
     * (from file, from {@link InputStream}, and via {@link JniUtils} directly) fold module
     * parameters into constants, match baseline ResNet18 predictions numerically, and reject
     * conflicting {@code trainParam=true}.
     */
    @Test
    public void testFreezeAndOptimizeForInference()
            throws IOException, TranslateException, ModelException {
        TestRequirements.notMacX86();

        Criteria<NDList, NDList> criteria =
                Criteria.builder()
                        .setTypes(NDList.class, NDList.class)
                        .optModelUrls("djl://ai.djl.pytorch/resnet/0.0.1/traced_resnet18")
                        .optProgress(new ProgressBar())
                        .build();
        try (ZooModel<NDList, NDList> baselineModel = criteria.loadModel();
                Predictor<NDList, NDList> basePredictor =
                        baselineModel.newPredictor(new NoopTranslator())) {
            Path modelDir = baselineModel.getModelPath();
            Path modelFile = modelDir.resolve("traced_resnet18.pt");
            Assert.assertTrue(baselineModel.getBlock().getParameters().size() > 0);

            NDArray input = baselineModel.getNDManager().ones(new Shape(1, 3, 224, 224));
            NDArray expected = basePredictor.predict(new NDList(input)).singletonOrThrow();

            // 1. File load with freeze=true
            try (Model frozen = Model.newInstance("traced_resnet18", Device.cpu())) {
                frozen.load(
                        modelDir, "traced_resnet18", Collections.singletonMap("freeze", "true"));
                Assert.assertEquals(frozen.getBlock().getParameters().size(), 0);
                try (Predictor<NDList, NDList> predictor =
                        frozen.newPredictor(new NoopTranslator())) {
                    NDArray in = frozen.getNDManager().ones(new Shape(1, 3, 224, 224));
                    NDArray actual = predictor.predict(new NDList(in)).singletonOrThrow();
                    Assertions.assertAlmostEquals(actual, expected, 1e-4, 1e-4);
                }
            }

            // 2. File load with optimizeForInference=true
            try (Model optimized = Model.newInstance("traced_resnet18", Device.cpu())) {
                optimized.load(
                        modelDir,
                        "traced_resnet18",
                        Collections.singletonMap("optimizeForInference", "true"));
                Assert.assertEquals(optimized.getBlock().getParameters().size(), 0);
                try (Predictor<NDList, NDList> predictor =
                        optimized.newPredictor(new NoopTranslator())) {
                    NDArray in = optimized.getNDManager().ones(new Shape(1, 3, 224, 224));
                    NDArray actual = predictor.predict(new NDList(in)).singletonOrThrow();
                    // Conv+BN fusion can shift float32 rounding slightly vs unfused execution
                    Assertions.assertAlmostEquals(actual, expected, 1e-3, 1e-3);
                }
            }

            // 3. Stream load with optimizeForInference=true
            try (Model streamOpt = Model.newInstance("traced_resnet18_stream", Device.cpu());
                    InputStream is = Files.newInputStream(modelFile)) {
                streamOpt.load(is, Collections.singletonMap("optimizeForInference", "true"));
                Assert.assertEquals(streamOpt.getBlock().getParameters().size(), 0);
                try (Predictor<NDList, NDList> predictor =
                        streamOpt.newPredictor(new NoopTranslator())) {
                    NDArray in = streamOpt.getNDManager().ones(new Shape(1, 3, 224, 224));
                    NDArray actual = predictor.predict(new NDList(in)).singletonOrThrow();
                    Assertions.assertAlmostEquals(actual, expected, 1e-3, 1e-3);
                }
            }

            // 4. Programmatic JniUtils.optimizeForInference on an already-loaded block
            try (Model prog = Model.newInstance("traced_resnet18", Device.cpu())) {
                prog.load(modelDir, "traced_resnet18");
                JniUtils.optimizeForInference((PtSymbolBlock) prog.getBlock());
                try (Predictor<NDList, NDList> predictor =
                        prog.newPredictor(new NoopTranslator())) {
                    NDArray in = prog.getNDManager().ones(new Shape(1, 3, 224, 224));
                    NDArray actual = predictor.predict(new NDList(in)).singletonOrThrow();
                    Assertions.assertAlmostEquals(actual, expected, 1e-3, 1e-3);
                }
            }

            // 5. Reject conflicting trainParam=true + optimizeForInference=true / freeze=true
            Map<String, String> conflictOpt = new HashMap<>();
            conflictOpt.put("trainParam", "true");
            conflictOpt.put("optimizeForInference", "true");
            try (Model bad = Model.newInstance("traced_resnet18", Device.cpu())) {
                Assert.assertThrows(
                        IllegalArgumentException.class,
                        () -> bad.load(modelDir, "traced_resnet18", conflictOpt));
            }
            Map<String, String> conflictFreeze = new HashMap<>();
            conflictFreeze.put("trainParam", "true");
            conflictFreeze.put("freeze", "true");
            try (Model bad = Model.newInstance("traced_resnet18", Device.cpu())) {
                Assert.assertThrows(
                        IllegalArgumentException.class,
                        () -> bad.load(modelDir, "traced_resnet18", conflictFreeze));
            }
        }
    }
}
