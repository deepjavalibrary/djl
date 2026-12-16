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

import ai.djl.Model;
import ai.djl.basicdataset.cv.CocoDetection;
import ai.djl.nn.Blocks;
import ai.djl.repository.Repository;
import ai.djl.training.DefaultTrainingConfig;
import ai.djl.training.Trainer;
import ai.djl.training.TrainingConfig;
import ai.djl.training.dataset.Batch;
import ai.djl.training.dataset.Dataset;
import ai.djl.training.loss.Loss;
import ai.djl.translate.TranslateException;
import ai.djl.util.Utils;

import org.testng.Assert;
import org.testng.annotations.Test;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;

public class CocoTest {

    // CocoDetection dataset requires manual download so disable it
    @Test(enabled = false)
    public void testCocoRemote() throws IOException, TranslateException {
        CocoDetection coco =
                CocoDetection.builder()
                        .optUsage(Dataset.Usage.TEST)
                        .setSampling(1, true)
                        .optLimit(3)
                        .build();

        try (Model model = Model.newInstance("model")) {
            TrainingConfig config = new DefaultTrainingConfig(Loss.l2Loss());
            model.setBlock(Blocks.identityBlock());
            try (Trainer trainer = model.newTrainer(config)) {
                for (Batch batch : trainer.iterateDataset(coco)) {
                    Assert.assertEquals(batch.getData().size(), 1);
                    Assert.assertEquals(batch.getLabels().size(), 1);
                    batch.close();
                }
            }
        }
    }

    @Test
    public void testImagePathsInsideDatasetDirectory() throws IOException, TranslateException {
        Path root = Files.createTempDirectory("coco");
        try {
            CocoDetection coco =
                    localDataset(
                            root,
                            3,
                            "http://images.cocodataset.org/val2017/000000397133.jpg",
                            "../../../../val2017/000000037777.jpg",
                            "val2017//000000252219.jpg");
            coco.prepare();
            Assert.assertEquals(coco.size(), 3);
        } finally {
            Utils.deleteQuietly(root);
        }
    }

    @Test
    public void testImagePathOutsideDatasetDirectory() throws IOException {
        String[] urls = {
            "http://images.cocodataset.org/val2017/../000000397133.jpg",
            "http://images.cocodataset.org/../..",
        };
        Path[] expected = {Paths.get("..", "000000397133.jpg"), Paths.get("..", "..")};
        for (int i = 0; i < urls.length; ++i) {
            Path root = Files.createTempDirectory("coco");
            try {
                CocoDetection coco = localDataset(root, 1, urls[i]);
                IOException e = Assert.expectThrows(IOException.class, coco::prepare);
                Assert.assertTrue(e.getMessage().endsWith(": " + expected[i]), e.getMessage());
            } finally {
                Utils.deleteQuietly(root);
            }
        }
    }

    @Test
    public void testUnlabeledImagePathOutsideDatasetDirectory() throws IOException {
        Path root = Files.createTempDirectory("coco");
        try {
            CocoDetection coco =
                    localDataset(
                            root,
                            1,
                            "http://images.cocodataset.org/val2017/000000397133.jpg",
                            "http://images.cocodataset.org/val2017/../000000037777.jpg");
            IOException e = Assert.expectThrows(IOException.class, coco::prepare);
            Path expected = Paths.get("..", "000000037777.jpg");
            Assert.assertTrue(e.getMessage().endsWith(": " + expected), e.getMessage());
        } finally {
            Utils.deleteQuietly(root);
        }
    }

    private static CocoDetection localDataset(Path root, int labeled, String... urls)
            throws IOException {
        StringBuilder images = new StringBuilder();
        StringBuilder annotations = new StringBuilder();
        for (int i = 0; i < urls.length; ++i) {
            if (i > 0) {
                images.append(',');
            }
            images.append("{\"id\":")
                    .append(i)
                    .append(",\"coco_url\":\"")
                    .append(urls[i])
                    .append("\"}");
            if (i >= labeled) {
                continue;
            }
            if (i > 0) {
                annotations.append(',');
            }
            annotations
                    .append("{\"id\":")
                    .append(i)
                    .append(",\"image_id\":")
                    .append(i)
                    .append(",\"bbox\":[1,2,3,4],\"area\":12,\"category_id\":1}");
        }
        String json =
                "{\"images\":["
                        + images
                        + "],\"annotations\":["
                        + annotations
                        + "],\"categories\":[{\"id\":1}]}";
        Path dir = root.resolve("annotations");
        Files.createDirectories(dir);
        Files.write(dir.resolve("instances_val2017.json"), json.getBytes(StandardCharsets.UTF_8));
        return CocoDetection.builder()
                .optUsage(Dataset.Usage.TEST)
                .optRepository(Repository.newInstance("coco", root))
                .setSampling(1, false)
                .build();
    }
}
