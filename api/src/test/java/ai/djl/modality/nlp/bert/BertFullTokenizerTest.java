/*
 * Copyright 2026 Amazon.com, Inc. or its affiliates. All Rights Reserved.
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
package ai.djl.modality.nlp.bert;

import ai.djl.modality.nlp.DefaultVocabulary;

import org.testng.Assert;
import org.testng.annotations.Test;

import java.util.Arrays;
import java.util.List;

public class BertFullTokenizerTest {

    @Test
    public void testTokenizeCjkIdeographs() {
        List<String> words =
                Arrays.asList(
                        "[UNK]", "我", "爱", "中", "国", "##爱", "##中", "##国", "a", "b", "!", "𠀀");
        DefaultVocabulary vocabulary = new DefaultVocabulary(words);
        List<String> expected = Arrays.asList("我", "爱", "中", "国");

        BertFullTokenizer uncased = new BertFullTokenizer(vocabulary, true);
        Assert.assertEquals(uncased.tokenize("我爱中国"), expected);
        Assert.assertEquals(uncased.tokenize("A𠀀!B"), Arrays.asList("a", "𠀀", "!", "b"));

        BertFullTokenizer cased = new BertFullTokenizer(vocabulary, false);
        Assert.assertEquals(cased.tokenize("我爱中国"), expected);
    }
}
