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
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.ndarray.types.SparseFormat;
import ai.djl.pytorch.engine.PtNDArray;
import ai.djl.pytorch.engine.PtNDManager;
import ai.djl.testing.TestRequirements;

import org.testng.Assert;
import org.testng.annotations.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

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
     * Exercises {@code StackInt64Array} across empty (0D), stack-backed (4D, exact 8D capacity),
     * and heap-fallback (10D) shapes.
     */
    @Test
    public void testStackInt64ArrayBoundaries() {
        TestRequirements.notMacX86();

        try (PtNDManager manager = (PtNDManager) NDManager.newBaseManager()) {
            // 0D scalar (empty jlongArray)
            NDArray scalar = manager.ones(new Shape(), DataType.FLOAT32);
            Assert.assertEquals(scalar.getShape(), new Shape());
            Assert.assertEquals(scalar.getFloat(), 1f);

            // 8D (exact stack buffer capacity)
            Shape s8 = new Shape(1, 1, 1, 1, 1, 1, 2, 3);
            NDArray a8 = manager.arange(6f).reshape(s8);
            Assert.assertEquals(a8.getShape(), s8);
            Assert.assertEquals(
                    a8.transpose(0, 1, 2, 3, 4, 5, 7, 6).getShape(),
                    new Shape(1, 1, 1, 1, 1, 1, 3, 2));

            // 10D (> 8 dims, exercises heap fallback)
            Shape s10 = new Shape(1, 1, 1, 1, 1, 1, 1, 1, 2, 3);
            NDArray a10 = manager.arange(6f).reshape(s10);
            Assert.assertEquals(a10.getShape(), s10);
            NDArray t10 = a10.transpose(0, 1, 2, 3, 4, 5, 6, 7, 9, 8);
            Assert.assertEquals(t10.getShape(), new Shape(1, 1, 1, 1, 1, 1, 1, 1, 3, 2));
            Assert.assertEquals(t10.toFloatArray(), new float[] {0f, 3f, 1f, 4f, 2f, 5f});
        }
    }

    /**
     * Exercises {@code StackArray<jlong, 64>} across empty (0), exact stack capacity (64), and
     * heap-fallback (80) element counts for {@link IValue} lists/tuples and tensor split/stack.
     */
    @Test
    public void testStackHandleArrayBoundaries() {
        TestRequirements.notMacX86();

        try (PtNDManager manager = (PtNDManager) NDManager.newBaseManager()) {
            for (int count : new int[] {0, 64, 80}) {
                long[] longs = new long[count];
                for (int i = 0; i < count; i++) {
                    longs[i] = i * 3L;
                }
                try (IValue list = IValue.listFrom(longs)) {
                    Assert.assertEquals(list.toLongArray(), longs);
                }

                IValue[] elems = new IValue[count];
                for (int i = 0; i < count; i++) {
                    elems[i] = IValue.from((long) i);
                }
                try (IValue tuple = IValue.tupleFrom(elems)) {
                    IValue[] roundTrip = tuple.toIValueTuple();
                    try {
                        Assert.assertEquals(roundTrip.length, count);
                        if (count > 0) {
                            Assert.assertEquals(roundTrip[0].toLong(), 0L);
                            Assert.assertEquals(roundTrip[count - 1].toLong(), count - 1L);
                        }
                    } finally {
                        for (IValue iv : roundTrip) {
                            iv.close();
                        }
                    }
                } finally {
                    for (IValue iv : elems) {
                        iv.close();
                    }
                }
            }

            // split + stack across the 64-element boundary
            for (int count : new int[] {64, 80}) {
                NDArray src = manager.arange(count);
                NDList parts = src.split(count);
                Assert.assertEquals(parts.size(), count);
                NDArray stacked = NDArrays.stack(parts);
                Assert.assertEquals(stacked.getShape(), new Shape(count, 1));
                Assert.assertEquals(stacked.reshape(count), src);
            }
        }
    }

    /**
     * Verifies {@code torchGrad} handles undefined gradients before {@code backward()} without
     * leaking native tensors.
     */
    @Test
    public void testUndefinedGradientReturnsZeros() {
        TestRequirements.notMacX86();

        try (PtNDManager manager = (PtNDManager) NDManager.newBaseManager()) {
            NDArray weight = manager.ones(new Shape(4), DataType.FLOAT32);
            weight.setRequiresGradient(true);
            NDArray grad = weight.getGradient();
            Assert.assertEquals(grad.toFloatArray(), new float[] {0f, 0f, 0f, 0f});
        }
    }
}
