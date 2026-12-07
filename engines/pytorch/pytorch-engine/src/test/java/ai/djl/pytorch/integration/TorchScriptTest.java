/*
 * Copyright 2020 Amazon.com, Inc. or its affiliates. All Rights Reserved.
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

import ai.djl.ModelException;
import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.pytorch.engine.PtNDArray;
import ai.djl.pytorch.engine.PtNDManager;
import ai.djl.pytorch.engine.PtSymbolBlock;
import ai.djl.pytorch.jni.IValueUtils;
import ai.djl.pytorch.jni.JniUtils;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.testing.TestRequirements;
import ai.djl.training.util.ProgressBar;
import ai.djl.translate.TranslateException;

import org.testng.Assert;
import org.testng.annotations.Test;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;

/** The file is for integration test for special TorchScript input. */
public class TorchScriptTest {

    @Test
    public void testDictInput() throws ModelException, IOException, TranslateException {
        TestRequirements.notMacX86();

        try (NDManager manager = NDManager.newBaseManager()) {
            Criteria<NDList, NDList> criteria =
                    Criteria.builder()
                            .setTypes(NDList.class, NDList.class)
                            .optModelUrls("https://resources.djl.ai/test-models/dict_input.zip")
                            .optProgress(new ProgressBar())
                            .build();

            Path modelFile;
            try (ZooModel<NDList, NDList> model = criteria.loadModel();
                    Predictor<NDList, NDList> predictor = model.newPredictor()) {
                PtNDArray array = (PtNDArray) manager.ones(new Shape(2, 2));
                array.setName("input1.input");
                NDList output = predictor.predict(new NDList(array));
                Assert.assertEquals(output.singletonOrThrow(), array);

                modelFile = model.getModelPath().resolve(model.getName() + ".pt");
            }

            criteria =
                    Criteria.builder()
                            .setTypes(NDList.class, NDList.class)
                            .optModelPath(modelFile)
                            .optProgress(new ProgressBar())
                            .build();

            try (ZooModel<NDList, NDList> model = criteria.loadModel()) {
                Assert.assertEquals(model.getName(), "dict_input");
            }
        }
    }

    @Test
    public void testInputOutput() throws IOException, ModelException {
        TestRequirements.notMacX86();

        Criteria<NDList, NDList> criteria =
                Criteria.builder()
                        .setTypes(NDList.class, NDList.class)
                        .optModelUrls("djl://ai.djl.pytorch/resnet/0.0.1/traced_resnet18")
                        .optProgress(new ProgressBar())
                        .build();
        try (ZooModel<NDList, NDList> model = criteria.loadModel()) {
            PtNDManager manager = (PtNDManager) model.getNDManager();
            Path modelFile = model.getModelPath().resolve("traced_resnet18.pt");
            try (InputStream is = Files.newInputStream(modelFile)) {
                PtSymbolBlock block = JniUtils.loadModule(manager, is, true, false);
                ByteArrayOutputStream os = new ByteArrayOutputStream();
                JniUtils.writeModule(block, os, true);
                ByteArrayInputStream bis = new ByteArrayInputStream(os.toByteArray());
                JniUtils.loadModule(manager, bis, true, true);
                bis.close();
                os.close();
            }
        }
    }

    @Test
    public void testGetMethodNames() throws ModelException, IOException {
        TestRequirements.notMacX86();

        Criteria<NDList, NDList> criteria =
                Criteria.builder()
                        .setTypes(NDList.class, NDList.class)
                        .optModelUrls("djl://ai.djl.pytorch/resnet/0.0.1/traced_resnet18")
                        .optProgress(new ProgressBar())
                        .build();
        try (ZooModel<NDList, NDList> model = criteria.loadModel()) {
            PtSymbolBlock block = (PtSymbolBlock) model.getBlock();
            String[] result = JniUtils.getMethodNames(block);
            Assert.assertEquals(result[0], "forward");
        }
    }

    /**
     * Verifies the direct positional-tensor forward path ({@code moduleForwardTensors}) produces
     * identical results to the general {@code moduleRunMethod} path (triggered via a named input)
     * and that the cached {@code forward} method stays valid across train/eval mode switches.
     */
    @Test
    public void testDirectTensorForwardMatchesGeneralPath() throws ModelException, IOException {
        TestRequirements.notMacX86();

        Criteria<NDList, NDList> criteria =
                Criteria.builder()
                        .setTypes(NDList.class, NDList.class)
                        .optModelUrls("djl://ai.djl.pytorch/resnet/0.0.1/traced_resnet18")
                        .optProgress(new ProgressBar())
                        .build();
        try (ZooModel<NDList, NDList> model = criteria.loadModel();
                NDManager manager = model.getNDManager().newSubManager()) {
            PtSymbolBlock block = (PtSymbolBlock) model.getBlock();
            PtNDArray unnamed = (PtNDArray) manager.ones(new Shape(1, 3, 224, 224));
            PtNDArray named = (PtNDArray) manager.ones(new Shape(1, 3, 224, 224));
            named.setName("x");

            // Direct fast path (unnamed native tensor) vs general moduleRunMethod path (named)
            NDList fastOut = IValueUtils.forward(block, new NDList(unnamed), false);
            NDList generalOut = IValueUtils.forward(block, new NDList(named), false);
            Assert.assertEquals(fastOut.singletonOrThrow(), generalOut.singletonOrThrow());

            // Cached forward method remains valid when running with isTrain=true and after eval()
            NDList trainOut = IValueUtils.forward(block, new NDList(unnamed), true);
            Assert.assertEquals(trainOut.singletonOrThrow().getShape(), new Shape(1, 1000));
            JniUtils.enableInferenceMode(block);
            NDList afterEvalOut = IValueUtils.forward(block, new NDList(unnamed), false);
            Assert.assertEquals(afterEvalOut.singletonOrThrow(), generalOut.singletonOrThrow());
        }
    }
}
