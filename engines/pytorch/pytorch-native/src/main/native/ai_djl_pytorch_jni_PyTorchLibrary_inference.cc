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
#include <torch/csrc/jit/python/update_graph_executor_opt.h>
#include <torch/script.h>

#ifdef USE_CUDA
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#endif

#include "ai_djl_pytorch_jni_PyTorchLibrary.h"
#include "djl_pytorch_ivalue_utils.h"
#include "djl_pytorch_jni_exception.h"
#include "djl_pytorch_utils.h"

// The file is the implementation for PyTorch inference operations

struct JITCallGuard {
#ifdef V1_10_X
  torch::autograd::AutoGradMode no_autograd_guard{false};
  torch::NoGradGuard no_grad;
#else
  c10::InferenceMode guard;
#endif
};

namespace {

// Holds a loaded TorchScript module along with a cached handle to its "forward"
// method (when present). LibTorch's Method::operator() is const and its owner_/function_
// pointers remain valid across eval()/train()/to() calls, so caching eliminates per-call
// method-name JNI string copies and CompilationUnit lookups on steady-state inference.
struct PtModuleHolder {
  torch::jit::Module module;
  c10::optional<torch::jit::Method> forward_method;

  explicit PtModuleHolder(torch::jit::Module m)
      : module(std::move(m)), forward_method(module.find_method("forward")) {}
};

template <typename Fn>
torch::IValue RunWithInferenceGuards(jboolean jis_train, jboolean jinference_separate_cuda_stream, Fn&& fn) {
  if (jis_train) {
    return fn();
  }
  JITCallGuard guard;
#ifdef USE_CUDA
  if (jinference_separate_cuda_stream && torch::cuda::is_available()) {
    c10::cuda::CUDAStream stream = c10::cuda::getStreamFromPool();
    c10::cuda::CUDAStreamGuard stream_guard(stream);
    return fn();
  }
#endif
  return fn();
}

}  // namespace

JNIEXPORT jlong JNICALL
Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleLoad__Ljava_lang_String_2_3IZ_3Ljava_lang_String_2_3Ljava_lang_String_2Z(
    JNIEnv* env, jobject jthis, jstring jpath, jintArray jarray, jboolean jmap_location, jobjectArray jefnames,
    jobjectArray jefvalues, jboolean jtrainParam) {
  API_BEGIN()
  const std::string path = djl::utils::jni::GetStringFromJString(env, jpath);
  const torch::Device device = utils::GetDeviceFromJDevice(env, jarray);
  std::unordered_map<std::string, std::string> map;
  size_t len = static_cast<size_t>(env->GetArrayLength(jefnames));
  for (size_t i = 0; i < len; ++i) {
    auto jname = (jstring) env->GetObjectArrayElement(jefnames, i);
    auto name = djl::utils::jni::GetStringFromJString(env, jname);
    map[name] = "";
  }

  if (!jtrainParam) {
    JITCallGuard guard;
    torch::jit::Module module;
    if (jmap_location) {
      module = torch::jit::load(path, device, map);
      module.eval();
    } else {
      module = torch::jit::load(path, torch::nullopt, map);
      module.eval();
      module.to(device);
    }
    const auto* module_ptr = new PtModuleHolder(std::move(module));
    for (size_t i = 0; i < len; ++i) {
      auto jname = (jstring) env->GetObjectArrayElement(jefnames, i);
      auto name = djl::utils::jni::GetStringFromJString(env, jname);
      env->SetObjectArrayElement(jefvalues, i, env->NewStringUTF(map[name].c_str()));
    }
    return reinterpret_cast<uintptr_t>(module_ptr);
  }
  torch::jit::Module module;
  if (jmap_location) {
    module = torch::jit::load(path, device, map);
    module.eval();
  } else {
    module = torch::jit::load(path, torch::nullopt, map);
    module.eval();
    module.to(device);
  }
  const auto* module_ptr = new PtModuleHolder(std::move(module));
  for (size_t i = 0; i < len; ++i) {
    auto jname = (jstring) env->GetObjectArrayElement(jefnames, i);
    auto name = djl::utils::jni::GetStringFromJString(env, jname);
    env->SetObjectArrayElement(jefvalues, i, env->NewStringUTF(map[name].c_str()));
  }
  return reinterpret_cast<uintptr_t>(module_ptr);
  API_END_RETURN()
}

JNIEXPORT jlong JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleLoad__Ljava_io_InputStream_2_3IZ_3BJ(
    JNIEnv* env, jobject jthis, jobject jis, jintArray jarray, jboolean jmap_location, jbyteArray arr, jlong size) {
  API_BEGIN()
  jclass is_class = env->GetObjectClass(jis);
  if (is_class == nullptr) {
    env->ThrowNew(NULL_PTR_EXCEPTION_CLASS, "Java inputStream class is not found");
    return -1;
  }
  jmethodID method_id = env->GetMethodID(is_class, "read", "([BII)I");
  if (method_id == nullptr) {
    env->ThrowNew(ENGINE_EXCEPTION_CLASS, "The read method in InputStream is not found");
    return -1;
  }
  std::ostringstream os;
  int len = env->GetArrayLength(arr);
  jbyte* data;
  if (size != -1) {
    for (; size > 0; size -= len) {
      if (size < len) {
        len = size;
      }
      env->CallIntMethod(jis, method_id, arr, 0, len);
      data = env->GetByteArrayElements(arr, JNI_FALSE);
      os.write(reinterpret_cast<char*>(data), len);
      env->ReleaseByteArrayElements(arr, data, JNI_ABORT);
    }
  } else {
    int available = 0;
    while (available != -1) {
      available = env->CallIntMethod(jis, method_id, arr, 0, len);
      if (available != -1) {
        data = env->GetByteArrayElements(arr, JNI_FALSE);
        os.write(reinterpret_cast<char*>(data), available);
        env->ReleaseByteArrayElements(arr, data, JNI_ABORT);
      }
    }
  }

  std::istringstream in(os.str());
  const torch::Device device = utils::GetDeviceFromJDevice(env, jarray);
  torch::jit::script::Module module;
  if (jmap_location) {
    module = torch::jit::load(in, device);
  } else {
    module = torch::jit::load(in);
    module.to(device);
  }
  auto* module_ptr = new PtModuleHolder(std::move(module));
  return reinterpret_cast<uintptr_t>(module_ptr);
  API_END_RETURN()
}

JNIEXPORT void JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleWrite(
    JNIEnv* env, jobject jthis, jlong module_handle, jobject jos, jbyteArray arr, jboolean jwrite_size) {
  API_BEGIN()
  auto* holder = reinterpret_cast<PtModuleHolder*>(module_handle);
#if defined(__ANDROID__)
  env->ThrowNew(ENGINE_EXCEPTION_CLASS, "This kind of mode is not supported on Android");
  return;
#endif
  std::ostringstream stream;
  holder->module.save(stream);
  auto str = stream.str();
  jclass os_class = env->GetObjectClass(jos);
  if (os_class == nullptr) {
    env->ThrowNew(NULL_PTR_EXCEPTION_CLASS, "Java OutputStream class is not found");
    return;
  }
  jmethodID method_id = env->GetMethodID(os_class, "write", "([BII)V");
  if (method_id == nullptr) {
    env->ThrowNew(ENGINE_EXCEPTION_CLASS, "The write method in OutputStream is not found");
    return;
  }
  if (jwrite_size) {
    auto jbytes = env->NewByteArray(8);
    int64_t length = str.size();
    char bytes[8];
    for (int i = 0; i < 8; i++) {
      bytes[i] = static_cast<int>(length >> (56 - 8 * i) & 0XFF);
    }
    env->SetByteArrayRegion(jbytes, 0, 8, (jbyte*) bytes);
    env->CallVoidMethod(jos, method_id, jbytes, 0, 8);
  }
  int len = env->GetArrayLength(arr);
  int i = 0;
  for (; i + len < str.length(); i += len) {
    auto substr = str.substr(i, i + len);
    env->SetByteArrayRegion(arr, 0, len, (jbyte*) substr.c_str());
    env->CallVoidMethod(jos, method_id, arr, 0, len);
  }
  auto last_len = str.length() - i;
  if (last_len > 0) {
    auto substr = str.substr(i, last_len);
    env->SetByteArrayRegion(arr, 0, last_len, (jbyte*) substr.c_str());
    env->CallVoidMethod(jos, method_id, arr, 0, last_len);
  }
  API_END()
}

JNIEXPORT void JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_setGraphExecutorOptimize(
    JNIEnv* env, jobject jthis, jboolean jenabled) {
  API_BEGIN()
  torch::jit::setGraphExecutorOptimize(jenabled);
  API_END()
}

JNIEXPORT void JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_torchSetBenchmarkCuDNN(
    JNIEnv* env, jobject jthis, jboolean jenabled) {
  API_BEGIN()
  torch::globalContext().setBenchmarkCuDNN(jenabled);
  API_END()
}

JNIEXPORT void JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleEval(
    JNIEnv* env, jobject jthis, jlong module_handle) {
  API_BEGIN()
  auto* holder = reinterpret_cast<PtModuleHolder*>(module_handle);
  holder->module.eval();
  API_END()
}

JNIEXPORT void JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleTrain(
    JNIEnv* env, jobject jthis, jlong module_handle) {
  API_BEGIN()
  auto* holder = reinterpret_cast<PtModuleHolder*>(module_handle);
  holder->module.train(true);
  API_END()
}

JNIEXPORT jlong JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleRunMethod(JNIEnv* env, jobject jthis,
    jlong module_handle, jstring jmethod_name, jlongArray jivalue_ptrs, jboolean jis_train,
    jboolean jinference_separate_cuda_stream) {
  API_BEGIN()
  auto* holder = reinterpret_cast<PtModuleHolder*>(module_handle);
  size_t len = env->GetArrayLength(jivalue_ptrs);
  auto method_name = djl::utils::jni::GetStringFromJString(env, jmethod_name);
  jlong* jptrs = env->GetLongArrayElements(jivalue_ptrs, JNI_FALSE);
  std::vector<torch::IValue> inputs;
  inputs.reserve(len);
  for (size_t i = 0; i < len; ++i) {
    inputs.emplace_back(*reinterpret_cast<torch::IValue*>(jptrs[i]));
  }
  env->ReleaseLongArrayElements(jivalue_ptrs, jptrs, JNI_ABORT);
  torch::IValue output = RunWithInferenceGuards(jis_train, jinference_separate_cuda_stream, [&]() {
    if (method_name == "forward" && holder->forward_method.has_value()) {
      return (*holder->forward_method)(std::move(inputs));
    }
    return holder->module.get_method(method_name)(std::move(inputs));
  });
  const auto* result_ptr = new torch::IValue(std::move(output));
  return reinterpret_cast<uintptr_t>(result_ptr);
  API_END_RETURN()
}

// Fast-path forward for positional native tensors: accepts torch::Tensor* handles directly
// (skipping per-input IValue heap allocation and deletion), runs the cached "forward" method,
// and flattens tensor-only outputs into a jlongArray of torch::Tensor* handles in a single JNI
// call. When the output contains non-tensor leaves (e.g. a dict or string), returns a 2-element
// sentinel array [0L, iValueHandle] so Java can unwrap it via IValue.toNDList without re-running
// forward.
JNIEXPORT jlongArray JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleForwardTensors(JNIEnv* env, jobject jthis,
    jlong module_handle, jlongArray jtensor_ptrs, jboolean jis_train, jboolean jinference_separate_cuda_stream) {
  API_BEGIN()
  auto* holder = reinterpret_cast<PtModuleHolder*>(module_handle);
  const auto len = static_cast<size_t>(env->GetArrayLength(jtensor_ptrs));
  constexpr size_t kStackCap = 64;
  jlong stack_ptrs[kStackCap];
  std::vector<jlong> heap_ptrs;
  jlong* ptrs = stack_ptrs;
  if (len > kStackCap) {
    heap_ptrs.resize(len);
    ptrs = heap_ptrs.data();
  }
  if (len > 0) {
    env->GetLongArrayRegion(jtensor_ptrs, 0, static_cast<jsize>(len), ptrs);
    if (env->ExceptionCheck()) {
      return nullptr;
    }
  }

  std::vector<torch::IValue> inputs;
  inputs.reserve(len);
  for (size_t i = 0; i < len; ++i) {
    inputs.emplace_back(*reinterpret_cast<torch::Tensor*>(ptrs[i]));
  }

  torch::IValue output = RunWithInferenceGuards(jis_train, jinference_separate_cuda_stream, [&]() {
    if (holder->forward_method.has_value()) {
      return (*holder->forward_method)(std::move(inputs));
    }
    return holder->module.get_method("forward")(std::move(inputs));
  });

  jlongArray flattened = djl::pytorch::ivalue::TryFlattenToTensorHandles(env, output, /*move_single_tensor=*/true);
  if (flattened != nullptr || env->ExceptionCheck()) {
    return flattened;
  }

  // Non-tensor output (e.g. dict or string): return [0L, iValueHandle] for Java fallback.
  // A valid torch::Tensor* pointer is never 0, so result[0] == 0 unambiguously marks fallback.
  jlongArray fallback = env->NewLongArray(2);
  if (fallback == nullptr) {
    return nullptr;
  }
  auto* result_ptr = new torch::IValue(std::move(output));
  jlong sentinel[2] = {0, static_cast<jlong>(reinterpret_cast<uintptr_t>(result_ptr))};
  env->SetLongArrayRegion(fallback, 0, 2, sentinel);
  if (env->ExceptionCheck()) {
    delete result_ptr;
    return nullptr;
  }
  return fallback;
  API_END_RETURN()
}

JNIEXPORT void JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_torchDeleteModule(
    JNIEnv* env, jobject jthis, jlong jhandle) {
  API_BEGIN()
  auto* holder = reinterpret_cast<PtModuleHolder*>(jhandle);
  delete holder;
  API_END()
}

JNIEXPORT void JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleSave(
    JNIEnv* env, jobject jthis, jlong jhandle, jstring jpath) {
  API_BEGIN()
  auto* holder = reinterpret_cast<PtModuleHolder*>(jhandle);
#if defined(__ANDROID__)
  env->ThrowNew(ENGINE_EXCEPTION_CLASS, "This kind of mode is not supported on Android");
  return;
#endif
  holder->module.save(djl::utils::jni::GetStringFromJString(env, jpath));
  API_END()
}

JNIEXPORT jlongArray JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleGetParams(
    JNIEnv* env, jobject jthis, jlong jhandle) {
  API_BEGIN()
  auto* holder = reinterpret_cast<PtModuleHolder*>(jhandle);
  std::vector<jlong> jptrs;
  for (const auto& tensor : holder->module.parameters()) {
    jptrs.push_back(reinterpret_cast<uintptr_t>(new torch::Tensor(tensor)));
  }
  size_t len = jptrs.size();
  jlongArray jarray = env->NewLongArray(len);
  env->SetLongArrayRegion(jarray, 0, len, jptrs.data());
  return jarray;
  API_END_RETURN()
}

JNIEXPORT jobjectArray JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleGetParamNames(
    JNIEnv* env, jobject jthis, jlong jhandle) {
  API_BEGIN()
  auto* holder = reinterpret_cast<PtModuleHolder*>(jhandle);
  std::vector<std::string> jptrs;
  for (const auto& named_tensor : holder->module.named_parameters()) {
    jptrs.push_back(named_tensor.name);
  }
  return djl::utils::jni::GetStringArrayFromVec(env, jptrs);
  API_END_RETURN()
}

JNIEXPORT jobjectArray JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleGetMethodNames(
    JNIEnv* env, jobject jthis, jlong jhandle) {
  API_BEGIN()
  auto* holder = reinterpret_cast<PtModuleHolder*>(jhandle);
  std::vector<std::string> jptrs;
  for (const auto& method : holder->module.get_methods()) {
    jptrs.push_back(method.name());
  }
  return djl::utils::jni::GetStringArrayFromVec(env, jptrs);
  API_END_RETURN()
}
