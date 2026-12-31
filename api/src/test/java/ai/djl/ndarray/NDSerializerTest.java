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
package ai.djl.ndarray;

import ai.djl.Device;
import ai.djl.ndarray.types.DataType;
import ai.djl.util.Float16Utils;

import org.testng.Assert;
import org.testng.annotations.Test;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Paths;

public class NDSerializerTest {

    @Test
    public void testNDSerializer() throws IOException {
        try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
            byte[] data = readFile("0d.npy");
            NDArray array = decode(manager, data);
            Assert.assertEquals(array.getDataType(), DataType.FLOAT64);
            Assert.assertEquals(array.getShape().dimension(), 0);
            Assert.assertEquals(array.toDoubleArray(), new double[] {1d});
            byte[] buf = encode(array);
            Assert.assertEquals(buf, data);

            data = readFile("1d.npy");
            array = decode(manager, data);
            Assert.assertEquals(array.getDataType(), DataType.INT64);
            Assert.assertEquals(array.getShape().dimension(), 1);
            Assert.assertEquals(array.toLongArray(), new long[] {1L});
            buf = encode(array);
            Assert.assertEquals(buf, data);

            data = readFile("2d.npy");
            array = decode(manager, data);
            Assert.assertEquals(array.getDataType(), DataType.INT32);
            Assert.assertEquals(array.getShape().dimension(), 2);
            Assert.assertEquals(array.toIntArray(), new int[] {1, 1});
            buf = encode(array);
            Assert.assertEquals(buf, data);

            data = readFile("boolean.npy");
            array = decode(manager, data);
            Assert.assertEquals(array.getDataType(), DataType.BOOLEAN);
            Assert.assertEquals(array.getShape().size(), 1);
            Assert.assertEquals(array.toBooleanArray(), new boolean[] {true});
            buf = encode(array);
            Assert.assertEquals(buf, data);

            data = readFile("fp16.npy");
            array = decode(manager, data);
            Assert.assertEquals(array.getDataType(), DataType.FLOAT16);
            Assert.assertEquals(array.getShape().size(), 1);
            float[] values = Float16Utils.fromByteBuffer(array.toByteBuffer());
            Assert.assertEquals(values[0], 1f);
            buf = encode(array);
            Assert.assertEquals(buf, data);

            data = readFile("fp32.npy");
            array = decode(manager, data);
            Assert.assertEquals(array.getDataType(), DataType.FLOAT32);
            Assert.assertEquals(array.getShape().size(), 1);
            Assert.assertEquals(array.toFloatArray(), new float[] {1f});
            buf = encode(array);
            Assert.assertEquals(buf, data);

            data = readFile("int8.npy");
            array = decode(manager, data);
            Assert.assertEquals(array.getDataType(), DataType.INT8);
            Assert.assertEquals(array.getShape().size(), 1);
            Assert.assertEquals(array.toByteArray(), new byte[] {1});
            buf = encode(array);
            Assert.assertEquals(buf, data);

            data = readFile("uint8.npy");
            array = decode(manager, data);
            Assert.assertEquals(array.getDataType(), DataType.UINT8);
            Assert.assertEquals(array.getShape().size(), 1);
            Assert.assertEquals(array.toByteArray(), new byte[] {1});
            buf = encode(array);
            Assert.assertEquals(buf, data);
        }
    }

    @Test
    public void testStringTensor() {
        try (NDManager manager = NDManager.newBaseManager("PyTorch")) {
            NDArray array = manager.create("hello");
            byte[] buf = array.encode();
            NDArray decoded = NDArray.decode(manager, buf);
            Assert.assertTrue(decoded.getShape().isScalar());

            array = manager.create(new String[] {"hello", "world"});
            buf = array.encode();
            decoded = NDArray.decode(manager, buf);
            Assert.assertEquals(decoded.getShape(), array.getShape());
            Assert.assertEquals(decoded.toStringArray()[1], "world");
            Assert.assertEquals(decoded, array);
        }
    }

    @Test
    public void testLongStringTensor() {
        try (NDManager manager = NDManager.newBaseManager("PyTorch")) {
            // encoded length needs both bytes of the 2-byte length prefix
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < 300; ++i) {
                sb.append((char) ('a' + i % 26));
            }
            String[] data = {sb.toString(), "world"};
            byte[] buf = manager.create(data).encode();
            NDArray decoded = NDArray.decode(manager, buf);
            Assert.assertEquals(decoded.toStringArray(), data);
        }
    }

    @Test
    public void testStringTensorCountMismatch() {
        try (NDManager manager = NDManager.newBaseManager("PyTorch")) {
            byte[] valid = manager.create(new String[] {"a", "b"}).encode();
            Assert.assertEquals(
                    NDArray.decode(manager, valid).toStringArray(), new String[] {"a", "b"});

            // count 1 vs shape (2)
            byte[] fewer = withStringCount(valid, 1);
            Assert.assertThrows(
                    IllegalArgumentException.class, () -> NDArray.decode(manager, fewer));
            // count 3 vs shape (2)
            byte[] more = withStringCount(valid, 3);
            Assert.assertThrows(
                    IllegalArgumentException.class, () -> NDArray.decode(manager, more));
            // negative count
            byte[] negative = withStringCount(valid, -1);
            Assert.assertThrows(
                    IllegalArgumentException.class, () -> NDArray.decode(manager, negative));
        }
    }

    /** Rewrites the string-count field, which sits right before the two encoded strings. */
    private static byte[] withStringCount(byte[] encoded, int count) {
        byte[] buf = encoded.clone();
        // trailing payload: 2 strings x (2-byte length + 1 byte) = 6 bytes, preceded by the count
        int offset = buf.length - 6 - 4;
        java.nio.ByteBuffer.wrap(buf, offset, 4).putInt(count);
        return buf;
    }

    private static byte[] encode(NDArray array) throws IOException {
        try (ByteArrayOutputStream bos = new ByteArrayOutputStream()) {
            NDSerializer.encodeAsNumpy(array, bos);
            bos.flush();
            return bos.toByteArray();
        }
    }

    private static NDArray decode(NDManager manager, byte[] data) throws IOException {
        try (ByteArrayInputStream bis = new ByteArrayInputStream(data)) {
            return NDList.decode(manager, bis).get(0);
        }
    }

    static byte[] readFile(String fileName) throws IOException {
        return Files.readAllBytes(Paths.get("src/test/resources/" + fileName));
    }
}
