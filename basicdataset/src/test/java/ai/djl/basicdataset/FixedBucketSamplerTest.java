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

import ai.djl.basicdataset.nlp.TatoebaEnglishFrenchDataset;
import ai.djl.basicdataset.nlp.TextDataset;
import ai.djl.basicdataset.utils.FixedBucketSampler;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.dataset.Record;
import ai.djl.translate.PaddingStackBatchifier;
import ai.djl.translate.TranslateException;
import ai.djl.util.Progress;

import org.testng.Assert;
import org.testng.annotations.Test;

import java.io.IOException;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.Iterator;
import java.util.List;
import java.util.Set;
import java.util.stream.Collectors;

public class FixedBucketSamplerTest {

    @Test
    public void testFixedBucketSampler() throws IOException, TranslateException {
        FixedBucketSampler fixedBucketSampler = new FixedBucketSampler(10, 10, false);
        TatoebaEnglishFrenchDataset dataset =
                TatoebaEnglishFrenchDataset.builder()
                        .setSampling(fixedBucketSampler)
                        .optDataBatchifier(
                                PaddingStackBatchifier.builder()
                                        .optIncludeValidLengths(true)
                                        .addPad(0, 0, (m) -> m.zeros(new Shape(1)), 10)
                                        .build())
                        .optLabelBatchifier(
                                PaddingStackBatchifier.builder()
                                        .optIncludeValidLengths(true)
                                        .addPad(0, 0, (m) -> m.ones(new Shape(1)), 10)
                                        .build())
                        .optLimit(200)
                        .build();

        dataset.prepare();

        Iterator<List<Long>> iterator = fixedBucketSampler.sample(dataset);
        long count = 0;
        Set<Long> indicesSet = new HashSet<>();
        while (iterator.hasNext()) {
            List<Long> indices = iterator.next();
            indicesSet.addAll(indices);
            count += indices.size();
        }
        Assert.assertEquals(count, dataset.size());
        Assert.assertEquals(indicesSet.size(), dataset.size());

        fixedBucketSampler = new FixedBucketSampler(10, 5, true);
        iterator = fixedBucketSampler.sample(dataset);
        count = 0;
        indicesSet.clear();
        while (iterator.hasNext()) {
            List<Long> indices = iterator.next();
            indicesSet.addAll(indices);
            count = count + indices.size();
        }
        Assert.assertEquals(count, dataset.size());
        Assert.assertEquals(indicesSet.size(), dataset.size());
    }

    @Test
    public void testBucketsAreOrderedByLength() {
        // sentence lengths 5..60, four sentences each
        List<TextDataset.Sample> samples = new ArrayList<>();
        for (int len = 5; len <= 60; ++len) {
            for (int i = 0; i < 4; ++i) {
                samples.add(new TextDataset.Sample(samples.size(), len));
            }
        }
        TextDataset dataset = new FixedLengthDataset(samples);

        // bucket keys are 15, 20, ..., 60: one bucket of 44 samples and nine of 20 samples
        Iterator<List<Long>> iterator = new FixedBucketSampler(10, 10, true).sample(dataset);
        int batches = 0;
        Set<Long> indicesSet = new HashSet<>();
        while (iterator.hasNext()) {
            List<Long> indices = iterator.next();
            indicesSet.addAll(indices);
            List<Integer> lengths =
                    indices.stream()
                            .map(i -> samples.get(i.intValue()).getSentenceLength())
                            .collect(Collectors.toList());
            int min = lengths.stream().mapToInt(Integer::intValue).min().getAsInt();
            int max = lengths.stream().mapToInt(Integer::intValue).max().getAsInt();
            Assert.assertTrue(max - min <= 10, "Batch mixes sentence lengths: " + lengths);
            ++batches;
        }
        Assert.assertEquals(indicesSet.size(), samples.size());
        Assert.assertEquals(batches, 23);
    }

    private static final class FixedLengthDataset extends TextDataset {

        FixedLengthDataset(List<Sample> samples) {
            super(new Builder().setSampling(1, false));
            this.samples = samples;
        }

        /** {@inheritDoc} */
        @Override
        public Record get(NDManager manager, long index) {
            throw new UnsupportedOperationException("Not implemented");
        }

        /** {@inheritDoc} */
        @Override
        protected long availableSize() {
            return samples.size();
        }

        /** {@inheritDoc} */
        @Override
        public void prepare(Progress progress) {}

        private static final class Builder extends TextDataset.Builder<Builder> {

            /** {@inheritDoc} */
            @Override
            protected Builder self() {
                return this;
            }
        }
    }
}
