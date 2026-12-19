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
package ai.djl.pytorch.jni;

import ai.djl.Device;
import ai.djl.engine.EngineException;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.ndarray.types.SparseFormat;
import ai.djl.pytorch.engine.PtNDArray;
import ai.djl.pytorch.engine.PtNDArrayEx;
import ai.djl.pytorch.engine.PtNDManager;
import ai.djl.testing.TestRequirements;

import org.testng.Assert;
import org.testng.annotations.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

public class JniUtilsTest {

    @Test
    public void testClearGpuCache() {
        TestRequirements.notMacX86();

        JniUtils.emptyCudaCache();
    }

    /**
     * {@code torchFromBlob} passes the direct buffer's address to {@code torch::from_blob}, which
     * records the pointer without checking that the buffer is large enough for the requested shape.
     * Reading the resulting tensor would then access memory past the end of the buffer. The JNI
     * layer now rejects an undersized buffer instead.
     *
     * <p>{@link NDManager#create(java.nio.Buffer, Shape, DataType)} already rejects this in Java,
     * so the buffer is handed to {@link JniUtils} directly in order to reach the native guard.
     */
    @Test
    public void testCreateNdRejectsUndersizedBuffer() {
        TestRequirements.notMacX86();

        try (PtNDManager manager = (PtNDManager) NDManager.newBaseManager()) {
            ByteBuffer data = ByteBuffer.allocateDirect(16).order(ByteOrder.nativeOrder());
            // 2^30 FLOAT32 elements need 4 GiB, which no 16-byte buffer can back.
            Shape shape = new Shape(1L << 30);
            Assert.assertThrows(
                    EngineException.class,
                    () ->
                            JniUtils.createNdFromByteBuffer(
                                    manager,
                                    data,
                                    shape,
                                    DataType.FLOAT32,
                                    SparseFormat.DENSE,
                                    Device.cpu()));
        }
    }

    /** {@code torchSet} reaches the same unchecked address, through a different native call. */
    @Test
    public void testSetRejectsUndersizedBuffer() {
        TestRequirements.notMacX86();

        try (PtNDManager manager = (PtNDManager) NDManager.newBaseManager()) {
            PtNDArray array = (PtNDArray) manager.zeros(new Shape(1000), DataType.FLOAT32);
            ByteBuffer data = ByteBuffer.allocateDirect(16).order(ByteOrder.nativeOrder());
            Assert.assertThrows(EngineException.class, () -> JniUtils.set(array, data));
        }
    }

    /** A buffer that exactly fits the requested shape must still be accepted. */
    @Test
    public void testCreateNdAcceptsExactlySizedBuffer() {
        TestRequirements.notMacX86();

        try (PtNDManager manager = (PtNDManager) NDManager.newBaseManager()) {
            ByteBuffer data = ByteBuffer.allocateDirect(16).order(ByteOrder.nativeOrder());
            data.asFloatBuffer().put(new float[] {1f, 2f, 3f, 4f});
            PtNDArray array =
                    JniUtils.createNdFromByteBuffer(
                            manager,
                            data,
                            new Shape(4),
                            DataType.FLOAT32,
                            SparseFormat.DENSE,
                            Device.cpu());
            Assert.assertEquals(array.toFloatArray(), new float[] {1f, 2f, 3f, 4f});
        }
    }

    /**
     * Verifies pre-populated {@link PtNDArray} metadata matches native queries across creation ops,
     * and that {@link PtNDArray#getNDArrayInternal()} initializes lazily for numeric tensors while
     * still rejecting string tensors.
     */
    @Test
    public void testPrePopulatedMetadataAndLazyInternal() {
        TestRequirements.notMacX86();

        try (PtNDManager manager = (PtNDManager) NDManager.newBaseManager(Device.cpu())) {
            ByteBuffer buf = ByteBuffer.allocateDirect(16).order(ByteOrder.nativeOrder());
            PtNDArray base = manager.create(buf, new Shape(2, 2), DataType.FLOAT32);
            PtNDArray coo =
                    (PtNDArray)
                            manager.createCoo(
                                    FloatBuffer.wrap(new float[] {1f, 2f}),
                                    new long[][] {{0, 1}, {1, 0}},
                                    new Shape(2, 2));
            PtNDArray[] arrays = {
                base,
                manager.create(new Shape(3, 4), DataType.INT64),
                (PtNDArray) manager.zeros(new Shape(2, 3), DataType.FLOAT32),
                (PtNDArray) manager.ones(new Shape(4), DataType.INT32),
                (PtNDArray) manager.full(new Shape(2, 2), 3f, DataType.FLOAT64),
                (PtNDArray) base.zerosLike(),
                (PtNDArray) base.onesLike(),
                (PtNDArray) manager.arange(0f, 5f, 1f, DataType.FLOAT32),
                (PtNDArray) manager.linspace(0f, 1f, 5),
                coo,
                (PtNDArray) manager.eye(3, 3, 0, DataType.FLOAT32),
                (PtNDArray) manager.randomInteger(0, 10, new Shape(5), DataType.INT64),
                (PtNDArray) manager.randomNormal(0f, 1f, new Shape(2, 2), DataType.FLOAT32),
                (PtNDArray) manager.randomUniform(0f, 1f, new Shape(2, 2), DataType.FLOAT32),
                (PtNDArray) manager.randomPermutation(6),
                (PtNDArray)
                        manager.ones(new Shape(2), DataType.FLOAT32).toType(DataType.INT64, true)
            };
            Assert.assertEquals(coo.getSparseFormat(), SparseFormat.COO);
            for (PtNDArray array : arrays) {
                Assert.assertEquals(array.getShape(), JniUtils.getShape(array));
                Assert.assertEquals(array.getDataType(), JniUtils.getDataType(array));
                Assert.assertEquals(array.getDevice(), JniUtils.getDevice(array));
                Assert.assertEquals(array.getSparseFormat(), JniUtils.getSparseFormat(array));
            }

            // Lazy PtNDArrayEx initialization returns and caches the same instance
            PtNDArrayEx ex1 = arrays[0].getNDArrayInternal();
            PtNDArrayEx ex2 = arrays[0].getNDArrayInternal();
            Assert.assertNotNull(ex1);
            Assert.assertSame(ex1, ex2);

            // String tensors must still throw UnsupportedOperationException
            NDArray strArray = manager.create("hello");
            Assert.assertThrows(UnsupportedOperationException.class, strArray::getNDArrayInternal);
        }
    }
}
