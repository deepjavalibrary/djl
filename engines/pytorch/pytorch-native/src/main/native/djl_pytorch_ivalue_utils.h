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
#ifndef DJL_TORCH_DJL_PYTORCH_IVALUE_UTILS_H
#define DJL_TORCH_DJL_PYTORCH_IVALUE_UTILS_H

#include <jni.h>
#include <torch/script.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace djl::pytorch::ivalue {

// Cap recursion depth when flattening nested tuples/lists of tensors in a single JNI call.
// Deeper structures fall back to the existing per-node Java traversal.
constexpr size_t kMaxFlattenDepth = 32;

inline bool CanFlattenToTensors(const torch::IValue& iv, size_t& count, size_t depth = 0) {
  if (depth > kMaxFlattenDepth) {
    return false;
  }
  if (iv.isTensor()) {
    ++count;
    return true;
  }
  if (iv.isList()) {
    for (const torch::IValue& elem : iv.toListRef()) {
      if (!CanFlattenToTensors(elem, count, depth + 1)) {
        return false;
      }
    }
    return true;
  }
  if (iv.isTuple()) {
    for (const torch::IValue& elem : iv.toTupleRef().elements()) {
      if (!CanFlattenToTensors(elem, count, depth + 1)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

inline void CollectFlattenedTensors(const torch::IValue& iv, std::vector<torch::Tensor*>& out) {
  if (iv.isTensor()) {
    out.push_back(new torch::Tensor(iv.toTensor()));
  } else if (iv.isList()) {
    for (const torch::IValue& elem : iv.toListRef()) {
      CollectFlattenedTensors(elem, out);
    }
  } else if (iv.isTuple()) {
    for (const torch::IValue& elem : iv.toTupleRef().elements()) {
      CollectFlattenedTensors(elem, out);
    }
  }
}

// Flattens an IValue whose leaves are all tensors (single Tensor, TensorList, or nested
// Tuple/List of Tensors) into a jlongArray of newly allocated torch::Tensor* handles.
//
// Returns nullptr without modifying `iv` when any leaf is non-tensor (e.g. dict or string) or
// when nesting exceeds kMaxFlattenDepth, allowing callers to fall back cleanly. Callers must
// check env->ExceptionCheck() on a nullptr return to distinguish JNI OOM from a fallback.
//
// When `move_single_tensor` is true and `iv` is a single tensor, the tensor is moved out of
// `iv` directly to avoid an extra intrusive_ptr refcount bump.
inline jlongArray TryFlattenToTensorHandles(JNIEnv* env, torch::IValue& iv, bool move_single_tensor) {
  if (iv.isTensor()) {
    jlongArray jarray = env->NewLongArray(1);
    if (jarray == nullptr) {
      return nullptr;
    }
    auto* tensor_ptr =
        move_single_tensor ? new torch::Tensor(std::move(iv).toTensor()) : new torch::Tensor(iv.toTensor());
    jlong handle = static_cast<jlong>(reinterpret_cast<uintptr_t>(tensor_ptr));
    env->SetLongArrayRegion(jarray, 0, 1, &handle);
    if (env->ExceptionCheck()) {
      delete tensor_ptr;
      return nullptr;
    }
    return jarray;
  }

  size_t count = 0;
  if (!CanFlattenToTensors(iv, count)) {
    return nullptr;
  }
  if (count == 0) {
    return env->NewLongArray(0);
  }

  // Allocate the Java array before allocating native torch::Tensor handles so an OOM in
  // NewLongArray cannot leak native memory; guard heap allocations with RAII cleanup.
  jlongArray jarray = env->NewLongArray(static_cast<jsize>(count));
  if (jarray == nullptr) {
    return nullptr;
  }

  struct TensorPtrListGuard {
    std::vector<torch::Tensor*> ptrs;
    bool committed = false;
    ~TensorPtrListGuard() {
      if (!committed) {
        for (torch::Tensor* p : ptrs) {
          delete p;
        }
      }
    }
  } guard;
  guard.ptrs.reserve(count);
  CollectFlattenedTensors(iv, guard.ptrs);

  constexpr size_t kStackCap = 64;
  jlong stack_buf[kStackCap];
  std::vector<jlong> heap_buf;
  jlong* handles = stack_buf;
  if (count > kStackCap) {
    heap_buf.resize(count);
    handles = heap_buf.data();
  }
  for (size_t i = 0; i < count; ++i) {
    handles[i] = static_cast<jlong>(reinterpret_cast<uintptr_t>(guard.ptrs[i]));
  }
  env->SetLongArrayRegion(jarray, 0, static_cast<jsize>(count), handles);
  if (env->ExceptionCheck()) {
    return nullptr;
  }
  guard.committed = true;
  return jarray;
}

}  // namespace djl::pytorch::ivalue

#endif  // DJL_TORCH_DJL_PYTORCH_IVALUE_UTILS_H
