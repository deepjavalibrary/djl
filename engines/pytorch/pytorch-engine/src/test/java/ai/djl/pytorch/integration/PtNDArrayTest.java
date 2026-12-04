/*
 * Copyright 2023 Amazon.com, Inc. or its affiliates. All Rights Reserved.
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
import ai.djl.engine.EngineException;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.testing.TestRequirements;

import org.testng.Assert;
import org.testng.annotations.Test;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;

public class PtNDArrayTest {

    @Test
    public void testComplexTensorCreation() {
        TestRequirements.notMacX86();

        try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
            Shape shape = new Shape(2);
            Assert.assertEquals(
                    manager.zeros(shape, DataType.COMPLEX64).getDataType(), DataType.COMPLEX64);
            Assert.assertEquals(
                    manager.ones(shape, DataType.COMPLEX64).getDataType(), DataType.COMPLEX64);
            Assert.assertEquals(
                    manager.create(shape, DataType.COMPLEX64).getDataType(), DataType.COMPLEX64);
        }
    }

    @Test
    public void testComplexTensorFromBuffer() {
        TestRequirements.notMacX86();

        try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
            float[] components = {3f, 4f, 5f, -12f};
            ByteBuffer data = manager.allocateDirect(components.length * Float.BYTES);
            data.asFloatBuffer().put(components);
            NDArray array = manager.create(data, new Shape(2), DataType.COMPLEX64);
            Assert.assertEquals(array.getDataType(), DataType.COMPLEX64);
            Assert.assertEquals(array.toByteBuffer().asFloatBuffer(), FloatBuffer.wrap(components));
        }
    }

    @Test
    public void testUnsupportedTensorDataType() {
        TestRequirements.notMacX86();

        try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
            Shape shape = new Shape(1);
            Assert.assertThrows(
                    EngineException.class, () -> manager.zeros(shape, DataType.UNKNOWN));
            ByteBuffer data = manager.allocateDirect(Integer.BYTES);
            for (DataType type : Arrays.asList(DataType.STRING, DataType.UNKNOWN)) {
                Assert.assertThrows(EngineException.class, () -> manager.create(data, shape, type));
                Assert.assertEquals(data.limit(), Integer.BYTES);
            }
        }
    }

    @Test
    public void testToUnsupportedDataType() {
        TestRequirements.notMacX86();

        try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
            NDArray array = manager.create(new int[] {1});
            Assert.assertThrows(EngineException.class, () -> array.toType(DataType.UNKNOWN, false));
        }
    }

    @Test
    public void testIntegerDataTypes() throws IOException {
        TestRequirements.notMacX86();

        // Values that use the full range of each type that fits in a Java long.
        Object[][] cases = {
            {DataType.INT16, new long[] {Short.MIN_VALUE, -1, 0, Short.MAX_VALUE}},
            {DataType.UINT16, new long[] {0, 1, 0x8000, 0xFFFF}},
            {DataType.UINT32, new long[] {0, 1, 0x8000_0000L, 0xFFFF_FFFFL}},
            {DataType.UINT64, new long[] {0, 1, 0xFFFF_FFFFL, Long.MAX_VALUE}}
        };
        try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
            NDList list = new NDList();
            for (Object[] c : cases) {
                DataType type = (DataType) c[0];
                long[] values = (long[]) c[1];
                Shape shape = new Shape(values.length);
                byte[] bytes = toLittleEndian(values, type.getNumOfBytes());
                String message = type.toString();

                Assert.assertEquals(manager.zeros(shape, type).getDataType(), type, message);
                NDArray ones = manager.ones(shape, type);
                Assert.assertEquals(ones.getDataType(), type, message);
                Assert.assertEquals(
                        ones.toType(DataType.INT64, false).toLongArray(),
                        new long[] {1, 1, 1, 1},
                        message);

                ByteBuffer data = manager.allocateDirect(bytes.length);
                data.put(bytes);
                data.rewind();
                NDArray array = manager.create(data, shape, type);
                Assert.assertEquals(array.getDataType(), type, message);
                Assert.assertEquals(array.toByteArray(), bytes, message);
                Assert.assertEquals(
                        array.toType(DataType.INT64, false).toLongArray(), values, message);

                NDArray converted = manager.create(values).toType(type, false);
                Assert.assertEquals(converted.getDataType(), type, message);
                Assert.assertEquals(converted.toByteArray(), bytes, message);

                NDArray decoded =
                        NDList.decode(manager, toNpy(type.asNumpy(), values.length, bytes))
                                .singletonOrThrow();
                Assert.assertEquals(decoded.getDataType(), type, message);
                Assert.assertEquals(decoded.getShape(), shape, message);
                Assert.assertEquals(decoded.toByteArray(), bytes, message);

                list.add(array);
            }

            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            list.encode(bos, NDList.Encoding.NPZ);
            NDList decoded = NDList.decode(manager, bos.toByteArray());
            Assert.assertEquals(decoded.size(), cases.length);
            for (int i = 0; i < cases.length; ++i) {
                Assert.assertEquals(decoded.get(i).getDataType(), cases[i][0]);
                Assert.assertEquals(decoded.get(i).toByteArray(), list.get(i).toByteArray());
            }
        }
    }

    @Test
    public void testBfloat16DataType() {
        TestRequirements.notMacX86();

        try (NDManager manager = NDManager.newBaseManager(Device.cpu())) {
            Shape shape = new Shape(4);
            Assert.assertEquals(
                    manager.zeros(shape, DataType.BFLOAT16).getDataType(), DataType.BFLOAT16);
            Assert.assertEquals(
                    manager.ones(shape, DataType.BFLOAT16).getDataType(), DataType.BFLOAT16);

            // Exactly representable in bfloat16: 8 significant bits.
            float[] values = {-2f, 0f, 1.5f, 256f};
            NDArray array = manager.create(values).toType(DataType.BFLOAT16, false);
            Assert.assertEquals(array.getDataType(), DataType.BFLOAT16);
            Assert.assertEquals(array.toType(DataType.FLOAT32, false).toFloatArray(), values);

            // bfloat16 is the upper half of a float32.
            ByteBuffer data = manager.allocateDirect(values.length * 2);
            data.order(ByteOrder.nativeOrder());
            for (float value : values) {
                data.putShort((short) (Float.floatToIntBits(value) >>> 16));
            }
            data.rewind();
            NDArray fromBuffer = manager.create(data, shape, DataType.BFLOAT16);
            Assert.assertEquals(fromBuffer.getDataType(), DataType.BFLOAT16);
            Assert.assertEquals(fromBuffer.toType(DataType.FLOAT32, false).toFloatArray(), values);
        }
    }

    private static byte[] toLittleEndian(long[] values, int width) {
        ByteBuffer bb = ByteBuffer.allocate(values.length * width).order(ByteOrder.LITTLE_ENDIAN);
        for (long value : values) {
            for (int i = 0; i < width; ++i) {
                bb.put((byte) (value >>> (8 * i)));
            }
        }
        return bb.array();
    }

    /** Builds a version 1.0 .npy file the way numpy writes one. */
    private static byte[] toNpy(String descr, int length, byte[] data) throws IOException {
        StringBuilder header =
                new StringBuilder("{'descr': '")
                        .append(descr)
                        .append("', 'fortran_order': False, 'shape': (")
                        .append(length)
                        .append(",), }");
        // magic (6) + version (2) + header length (2) + header + '\n' is a multiple of 64
        while ((10 + header.length() + 1) % 64 != 0) {
            header.append(' ');
        }
        header.append('\n');
        byte[] headerBytes = header.toString().getBytes(StandardCharsets.US_ASCII);
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        bos.write(new byte[] {(byte) 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0});
        bos.write(headerBytes.length & 0xFF);
        bos.write(headerBytes.length >>> 8);
        bos.write(headerBytes);
        bos.write(data);
        return bos.toByteArray();
    }

    @Test
    public void testStringTensor() {
        TestRequirements.notMacX86();

        try (NDManager manager = NDManager.newBaseManager()) {
            String[] str = {"a", "b", "c"};
            NDArray arr = manager.create(str);
            Assert.assertEquals(arr.toString(), Arrays.toString(str));
            Assert.assertEquals(arr.toDebugString(), Arrays.toString(str));
            Assert.assertEquals(arr.toDebugString(true), Arrays.toString(str));

            Assert.assertThrows(UnsupportedOperationException.class, () -> arr.get(0));
        }
    }

    @Test
    public void testLargeTensor() {
        TestRequirements.notMacX86();

        try (NDManager manager = NDManager.newBaseManager()) {
            NDArray array = manager.zeros(new Shape(10 * 2850, 18944), DataType.FLOAT32);
            Assert.assertThrows(EngineException.class, array::toByteArray);
        }
    }
}
