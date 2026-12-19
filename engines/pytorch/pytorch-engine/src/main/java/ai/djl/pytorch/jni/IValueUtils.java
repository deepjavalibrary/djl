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

package ai.djl.pytorch.jni;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.pytorch.engine.PtNDArray;
import ai.djl.pytorch.engine.PtNDManager;
import ai.djl.pytorch.engine.PtSymbolBlock;
import ai.djl.util.Pair;
import ai.djl.util.PairList;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** IValueUtils is utility class to deal with IValue in PyTorch. */
public final class IValueUtils {

    private static final Pattern PATTERN_LIST = Pattern.compile("\\w+\\[]");
    private static final Pattern PATTERN_TUPLE = Pattern.compile("\\w+\\(\\)");
    private static final Pattern PATTERN_TUPLE_OF_TUPLE = Pattern.compile("\\w+(\\([\\d,]+\\))");
    private static final Pattern PATTERN_TUPLE_OF_MAP = Pattern.compile("(\\w+)(\\[\\d+/\\w+])");
    private static final boolean CUDA_STREAM =
            Boolean.getBoolean("ai.djl.pytorch.enable_cuda_stream");

    private IValueUtils() {}

    /**
     * Runs the forward of PyTorch module.
     *
     * @param block the block that contains PyTorch module
     * @param inputs the input {@link NDList}
     * @param isTrain if running on training mode
     * @return the result {@link NDList}
     */
    public static NDList forward(PtSymbolBlock block, NDList inputs, boolean isTrain) {
        Pair<IValue[], String> inputPair = getInputs(inputs);
        IValue[] ivalues = inputPair.getKey();
        String method = inputPair.getValue();
        long[] iValueHandles = new long[ivalues.length];
        for (int i = 0; i < ivalues.length; i++) {
            iValueHandles[i] = ivalues[i].getHandle();
        }
        long result =
                PyTorchLibrary.LIB.moduleRunMethod(
                        block.getHandle(), method, iValueHandles, isTrain, CUDA_STREAM);
        PtNDManager manager = (PtNDManager) inputs.get(0).getManager();
        for (IValue ivalue : ivalues) {
            ivalue.close();
        }
        try (IValue iValue = new IValue(result)) {
            return iValue.toNDList(manager);
        }
    }

    /**
     * Runs the forward of PyTorch module.
     *
     * @param block the block that contains PyTorch module
     * @param inputs the input {@link IValue}
     * @return the result {@link IValue}
     */
    public static IValue forward(PtSymbolBlock block, IValue[] inputs) {
        return runMethod(block, "forward", inputs);
    }

    /**
     * Runs the method of PyTorch module.
     *
     * @param block the block that contains PyTorch module
     * @param methodName the name of method for calling
     * @param inputs the input {@link IValue}
     * @return the result {@link IValue}
     */
    public static IValue runMethod(PtSymbolBlock block, String methodName, IValue... inputs) {
        long[] iValueHandles = new long[inputs.length];
        for (int i = 0; i < inputs.length; i++) {
            iValueHandles[i] = inputs[i].getHandle();
        }
        return new IValue(
                PyTorchLibrary.LIB.moduleRunMethod(
                        block.getHandle(), methodName, iValueHandles, false, CUDA_STREAM));
    }

    private static int hashMapCapacity(int expectedSize) {
        // Minimum initial capacity for HashMap's 0.75 load factor without rehashing
        // (JDK 17 equivalent of HashMap.newHashMap).
        return expectedSize + (expectedSize + 2) / 3;
    }

    private static Map<String, Integer> ensureIndexMap(Map<String, Integer> indexMap) {
        // Most models take only a few distinct composite inputs even when an NDList has many
        // tensors (e.g. one dict with dozens of keys); start small to avoid over-allocation.
        return indexMap != null ? indexMap : new HashMap<>(4);
    }

    private static int addToMap(
            Map<String, Integer> map, String key, List<PairList<String, PtNDArray>> list) {
        return map.computeIfAbsent(
                key,
                k -> {
                    list.add(new PairList<>());
                    return list.size() - 1;
                });
    }

    static Pair<IValue[], String> getInputs(NDList ndList) {
        // Fast path for the common unnamed positional-tensor case: skip intermediate PairList and
        // Map allocations completely.
        int inputSize = ndList.size();
        boolean allUnnamed = true;
        for (int i = 0; i < inputSize; i++) {
            if (ndList.get(i).getName() != null) {
                allUnnamed = false;
                break;
            }
        }
        if (allUnnamed) {
            IValue[] ret = new IValue[inputSize];
            for (int i = 0; i < inputSize; i++) {
                ret[i] = IValue.from((PtNDArray) ndList.get(i));
            }
            return new Pair<>(ret, "forward");
        }

        List<PairList<String, PtNDArray>> outputs = new ArrayList<>(inputSize);
        Map<String, Integer> indexMap = null;
        String methodName = "forward";
        for (NDArray array : ndList) {
            String name = array.getName();
            if (name == null) {
                PairList<String, PtNDArray> pl = new PairList<>(1);
                pl.add(null, (PtNDArray) array);
                outputs.add(pl);
                continue;
            }
            int dot = name.indexOf('.');
            if (dot >= 0) {
                indexMap = ensureIndexMap(indexMap);
                int index = addToMap(indexMap, name.substring(0, dot), outputs);
                PairList<String, PtNDArray> pl = outputs.get(index);
                pl.add(name.substring(dot + 1), (PtNDArray) array);
            } else if (name.startsWith("module_method:")) {
                methodName = name.substring(14);
            } else if (!name.isEmpty()
                    && (name.charAt(name.length() - 1) == ']'
                            || name.charAt(name.length() - 1) == ')')) {
                Matcher m;
                if (PATTERN_LIST.matcher(name).matches()) {
                    indexMap = ensureIndexMap(indexMap);
                    int index = addToMap(indexMap, name, outputs);
                    PairList<String, PtNDArray> pl = outputs.get(index);
                    pl.add("[]", (PtNDArray) array);
                } else if (PATTERN_TUPLE.matcher(name).matches()) {
                    indexMap = ensureIndexMap(indexMap);
                    int index = addToMap(indexMap, name, outputs);
                    PairList<String, PtNDArray> pl = outputs.get(index);
                    pl.add("()", (PtNDArray) array);
                } else if ((m = PATTERN_TUPLE_OF_TUPLE.matcher(name)).matches()) {
                    indexMap = ensureIndexMap(indexMap);
                    int index = addToMap(indexMap, name, outputs);
                    String key = m.group(1);
                    PairList<String, PtNDArray> pl = outputs.get(index);
                    pl.add(key, (PtNDArray) array);
                } else if ((m = PATTERN_TUPLE_OF_MAP.matcher(name)).matches()) {
                    indexMap = ensureIndexMap(indexMap);
                    String ivalueName = m.group(1);
                    int index = addToMap(indexMap, ivalueName, outputs);
                    String key = m.group(2);
                    PairList<String, PtNDArray> pl = outputs.get(index);
                    pl.add(key, (PtNDArray) array);
                } else {
                    PairList<String, PtNDArray> pl = new PairList<>(1);
                    pl.add(null, (PtNDArray) array);
                    outputs.add(pl);
                }
            } else {
                PairList<String, PtNDArray> pl = new PairList<>(1);
                pl.add(null, (PtNDArray) array);
                outputs.add(pl);
            }
        }
        IValue[] ret = new IValue[outputs.size()];
        for (int i = 0; i < outputs.size(); ++i) {
            PairList<String, PtNDArray> pl = outputs.get(i);
            String key = pl.get(0).getKey();
            if (key == null) {
                // not List, Dict, Tuple input
                ret[i] = IValue.from(pl.get(0).getValue());
            } else if ("[]".equals(key)) {
                // list
                PtNDArray[] arrays = pl.values().toArray(new PtNDArray[0]);
                ret[i] = IValue.listFrom(arrays);
            } else if ("()".equals(key)) {
                // Tuple
                List<PtNDArray> values = pl.values();
                IValue[] arrays = new IValue[values.size()];
                for (int j = 0; j < arrays.length; j++) {
                    arrays[j] = IValue.from(values.get(j));
                }
                ret[i] = IValue.tupleFrom(arrays);
            } else if (key.startsWith("[")) {
                // Tuple of map
                int mapCapacity = Math.min(hashMapCapacity(pl.size()), 16);
                Map<String, PtNDArray> map = null;
                List<IValue> ivalues = new ArrayList<>();
                String index = null;
                for (Pair<String, PtNDArray> pair : pl) {
                    String name = pair.getKey();
                    name = name.substring(1, name.length() - 1);
                    String[] token = name.split("/");
                    if (!token[0].equals(index)) {
                        if (map != null) {
                            ivalues.add(IValue.stringMapFrom(map));
                        }
                        index = token[0];
                        map = new HashMap<>(mapCapacity);
                    }
                    map.put(token[1], pair.getValue());
                }
                if (map != null) {
                    ivalues.add(IValue.stringMapFrom(map));
                }
                IValue[] arrays = ivalues.toArray(new IValue[0]);
                ret[i] = IValue.tupleFrom(arrays);
            } else if (key.startsWith("(")) {
                // Tuple of tuple
                String[] keys = key.substring(1, key.length() - 1).split(",");
                int[] dim = new int[keys.length];
                int product = 1;
                for (int j = 0; j < keys.length; j++) {
                    dim[j] = Integer.parseInt(keys[j]);
                    product *= dim[j];
                }
                List<PtNDArray> arrays = pl.values();
                if (product != arrays.size()) {
                    throw new IllegalArgumentException("Invalid NDList tuple size: " + key);
                }
                ret[i] = IValueUtils.toTupleIValueRecur(arrays, dim, 0, 0).getKey();
            } else {
                @SuppressWarnings("PMD.UseConcurrentHashMap")
                Map<String, PtNDArray> map = new HashMap<>(hashMapCapacity(pl.size()));
                for (Pair<String, PtNDArray> pair : pl) {
                    map.put(pair.getKey(), pair.getValue());
                }
                ret[i] = IValue.stringMapFrom(map);
            }
        }
        return new Pair<>(ret, methodName);
    }

    private static Pair<IValue, Integer> toTupleIValueRecur(
            List<PtNDArray> list, int[] dims, int start, int level) {
        if (dims.length - 1 == level) {
            int dim = dims[level];
            IValue[] iValues = new IValue[dim];
            for (int i = 0; i < dim; i++) {
                iValues[i] = IValue.from(list.get(i + start));
            }
            return new Pair<>(IValue.tupleFrom(iValues), Math.toIntExact((start + dim)));
        }

        IValue[] output = new IValue[dims[0]];
        for (int j = 0; j < dims[level]; j++) {
            Pair<IValue, Integer> p = toTupleIValueRecur(list, dims, start, level + 1);
            start = p.getValue();
            output[j] = p.getKey();
        }
        return new Pair<>(IValue.tupleFrom(output), start);
    }
}
