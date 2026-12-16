/*
 * Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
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
package ai.djl.basicdataset;

import ai.djl.basicdataset.cv.BananaDetection;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.repository.Repository;
import ai.djl.testing.Assertions;
import ai.djl.training.dataset.Batch;
import ai.djl.training.dataset.Dataset;
import ai.djl.translate.TranslateException;
import ai.djl.util.JsonUtils;
import ai.djl.util.Utils;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;

import org.testng.Assert;
import org.testng.annotations.Test;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

public class BananaTest {

    @Test
    public void testBananaRemote() throws IOException, TranslateException {
        BananaDetection bananaDetection =
                BananaDetection.builder()
                        .setSampling(32, false)
                        .optUsage(Dataset.Usage.TRAIN)
                        .build();

        bananaDetection.prepare();
        NDManager manager = NDManager.newBaseManager();

        for (Batch batch : bananaDetection.getData(manager)) {

            for (int i = 0; i < 1; i++) {
                NDArray imgLabel = batch.getLabels().get(0).get(i);
                Assertions.assertAlmostEquals(
                        imgLabel,
                        manager.create(
                                new float[] {0f, 0.4063f, 0.0781f, 0.5586f, 0.2266f},
                                new Shape(1, 5)));
            }
            break;
        }
    }

    @Test
    public void testImagePathsInsideDatasetDirectory() throws IOException, TranslateException {
        Path root = Files.createTempDirectory("banana");
        try {
            BananaDetection dataset = localDataset(root, "0.png", "../test/1.png");
            dataset.prepare();
            Assert.assertEquals(dataset.size(), 2);
        } finally {
            Utils.deleteQuietly(root);
        }
    }

    @Test
    public void testImagePathOutsideDatasetDirectory() throws IOException {
        String[] names = {"../../0.png", fileSystemRoot().resolve("1.png").toString()};
        for (String name : names) {
            Path root = Files.createTempDirectory("banana");
            try {
                BananaDetection dataset = localDataset(root, name);
                IOException e = Assert.expectThrows(IOException.class, dataset::prepare);
                Assert.assertTrue(e.getMessage().endsWith(": " + name), e.getMessage());
            } finally {
                Utils.deleteQuietly(root);
            }
        }
    }

    private static Path fileSystemRoot() {
        return Paths.get("").toAbsolutePath().getRoot();
    }

    private static BananaDetection localDataset(Path root, String... names) throws IOException {
        JsonObject index = new JsonObject();
        for (String name : names) {
            index.add(name, JsonUtils.GSON.fromJson("[0,0.1,0.1,0.2,0.2]", JsonArray.class));
        }
        Path dir = root.resolve("train");
        Files.createDirectories(dir);
        Files.write(dir.resolve("index.file"), index.toString().getBytes(StandardCharsets.UTF_8));
        return BananaDetection.builder()
                .optUsage(Dataset.Usage.TRAIN)
                .optRepository(Repository.newInstance("banana", root))
                .setSampling(1, false)
                .build();
    }
}
