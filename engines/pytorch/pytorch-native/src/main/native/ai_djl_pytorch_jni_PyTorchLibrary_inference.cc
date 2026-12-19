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

#include <algorithm>
#include <istream>
#include <streambuf>
#include <vector>

#include "ai_djl_pytorch_jni_PyTorchLibrary.h"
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
    const auto* module_ptr = new torch::jit::Module(module);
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
  const auto* module_ptr = new torch::jit::Module(module);
  for (size_t i = 0; i < len; ++i) {
    auto jname = (jstring) env->GetObjectArrayElement(jefnames, i);
    auto name = djl::utils::jni::GetStringFromJString(env, jname);
    env->SetObjectArrayElement(jefvalues, i, env->NewStringUTF(map[name].c_str()));
  }
  return reinterpret_cast<uintptr_t>(module_ptr);
  API_END_RETURN()
}

namespace {

// Non-owning, seekable std::streambuf over a contiguous byte buffer.
// Allows torch::jit::load(std::istream&) (whose ZIP reader calls seekg/tellg) to read directly
// from a single std::vector<char> without copying through ostringstream/istringstream.
class MemoryStreambuf : public std::streambuf {
 public:
  MemoryStreambuf(char* data, size_t size) { setg(data, data, data + size); }

 protected:
  pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which) override {
    if (!(which & std::ios_base::in)) {
      return pos_type(off_type(-1));
    }
    const off_type len = egptr() - eback();
    off_type base = 0;
    if (dir == std::ios_base::beg) {
      base = 0;
    } else if (dir == std::ios_base::cur) {
      base = gptr() - eback();
    } else if (dir == std::ios_base::end) {
      base = len;
    } else {
      return pos_type(off_type(-1));
    }
    // Check integer bounds before pointer arithmetic to avoid out-of-range pointer UB.
    if (off < -base || off > len - base) {
      return pos_type(off_type(-1));
    }
    const off_type pos = base + off;
    setg(eback(), eback() + pos, egptr());
    return pos_type(pos);
  }

  pos_type seekpos(pos_type pos, std::ios_base::openmode which) override {
    return seekoff(off_type(pos), std::ios_base::beg, which);
  }
};

}  // namespace

JNIEXPORT jlong JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleLoad__Ljava_io_InputStream_2_3IZ_3BJ(
    JNIEnv* env, jobject jthis, jobject jis, jintArray jarray, jboolean jmap_location, jbyteArray arr, jlong size) {
  API_BEGIN()
  jclass is_class = env->GetObjectClass(jis);
  if (is_class == nullptr) {
    env->ThrowNew(NULL_PTR_EXCEPTION_CLASS, "Java inputStream class is not found");
    return -1;
  }
  jmethodID method_id = env->GetMethodID(is_class, "read", "([BII)I");
  env->DeleteLocalRef(is_class);
  if (method_id == nullptr) {
    env->ThrowNew(ENGINE_EXCEPTION_CLASS, "The read method in InputStream is not found");
    return -1;
  }
  const jint buf_len = env->GetArrayLength(arr);
  std::vector<char> buffer;
  if (size > 0) {
    buffer.reserve(static_cast<size_t>(size));
  }
  if (size != -1) {
    jlong remaining = size;
    while (remaining > 0) {
      const jint to_read = (remaining < buf_len) ? static_cast<jint>(remaining) : buf_len;
      const jint bytes_read = env->CallIntMethod(jis, method_id, arr, 0, to_read);
      if (env->ExceptionCheck()) {
        return -1;
      }
      if (bytes_read <= 0) {
        break;
      }
      const size_t old_size = buffer.size();
      buffer.resize(old_size + static_cast<size_t>(bytes_read));
      env->GetByteArrayRegion(arr, 0, bytes_read, reinterpret_cast<jbyte*>(buffer.data() + old_size));
      remaining -= bytes_read;
    }
  } else {
    while (true) {
      const jint bytes_read = env->CallIntMethod(jis, method_id, arr, 0, buf_len);
      if (env->ExceptionCheck()) {
        return -1;
      }
      if (bytes_read == -1) {
        break;
      }
      if (bytes_read > 0) {
        const size_t old_size = buffer.size();
        buffer.resize(old_size + static_cast<size_t>(bytes_read));
        env->GetByteArrayRegion(arr, 0, bytes_read, reinterpret_cast<jbyte*>(buffer.data() + old_size));
      }
    }
  }

  MemoryStreambuf mem_buf(buffer.data(), buffer.size());
  std::istream in(&mem_buf);
  const torch::Device device = utils::GetDeviceFromJDevice(env, jarray);
  torch::jit::script::Module module;
  if (jmap_location) {
    module = torch::jit::load(in, device);
  } else {
    module = torch::jit::load(in);
    module.to(device);
  }
  auto* module_ptr = new torch::jit::script::Module(std::move(module));
  return reinterpret_cast<uintptr_t>(module_ptr);
  API_END_RETURN()
}

JNIEXPORT void JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleWrite(
    JNIEnv* env, jobject jthis, jlong module_handle, jobject jos, jbyteArray arr, jboolean jwrite_size) {
  API_BEGIN()
  auto* module_ptr = reinterpret_cast<torch::jit::script::Module*>(module_handle);
#if defined(__ANDROID__)
  env->ThrowNew(ENGINE_EXCEPTION_CLASS, "This kind of mode is not supported on Android");
  return;
#endif
  std::ostringstream stream;
  module_ptr->save(stream);
  const std::string str = stream.str();
  jclass os_class = env->GetObjectClass(jos);
  if (os_class == nullptr) {
    env->ThrowNew(NULL_PTR_EXCEPTION_CLASS, "Java OutputStream class is not found");
    return;
  }
  jmethodID method_id = env->GetMethodID(os_class, "write", "([BII)V");
  env->DeleteLocalRef(os_class);
  if (method_id == nullptr) {
    env->ThrowNew(ENGINE_EXCEPTION_CLASS, "The write method in OutputStream is not found");
    return;
  }
  if (jwrite_size) {
    auto jbytes = env->NewByteArray(8);
    int64_t length = str.size();
    char bytes[8];
    for (int i = 0; i < 8; i++) {
      bytes[i] = static_cast<char>((length >> (56 - 8 * i)) & 0XFF);
    }
    env->SetByteArrayRegion(jbytes, 0, 8, reinterpret_cast<const jbyte*>(bytes));
    env->CallVoidMethod(jos, method_id, jbytes, 0, 8);
    env->DeleteLocalRef(jbytes);
    if (env->ExceptionCheck()) {
      return;
    }
  }
  const auto len = static_cast<size_t>(env->GetArrayLength(arr));
  TORCH_CHECK(len > 0, "Output buffer array must not be empty");
  size_t i = 0;
  while (i < str.size()) {
    const auto chunk = static_cast<jsize>(std::min(len, str.size() - i));
    env->SetByteArrayRegion(arr, 0, chunk, reinterpret_cast<const jbyte*>(str.data() + i));
    env->CallVoidMethod(jos, method_id, arr, 0, chunk);
    if (env->ExceptionCheck()) {
      return;
    }
    i += static_cast<size_t>(chunk);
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
  auto* module_ptr = reinterpret_cast<torch::jit::script::Module*>(module_handle);
  module_ptr->eval();
  API_END()
}

JNIEXPORT void JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleTrain(
    JNIEnv* env, jobject jthis, jlong module_handle) {
  API_BEGIN()
  auto* module_ptr = reinterpret_cast<torch::jit::script::Module*>(module_handle);
  module_ptr->train(true);
  API_END()
}

JNIEXPORT jlong JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleRunMethod(JNIEnv* env, jobject jthis,
    jlong module_handle, jstring jmethod_name, jlongArray jivalue_ptrs, jboolean jis_train,
    jboolean jinference_separate_cuda_stream) {
  API_BEGIN()
  auto* module_ptr = reinterpret_cast<torch::jit::script::Module*>(module_handle);
  const auto len = static_cast<size_t>(env->GetArrayLength(jivalue_ptrs));
  auto method_name = djl::utils::jni::GetStringFromJString(env, jmethod_name);
  utils::StackArray<jlong, 64> jptrs(len);
  if (len > 0) {
    env->GetLongArrayRegion(jivalue_ptrs, 0, static_cast<jsize>(len), jptrs.data());
  }
  std::vector<torch::IValue> inputs;
  inputs.reserve(len);
  for (size_t i = 0; i < len; ++i) {
    inputs.emplace_back(*reinterpret_cast<const torch::IValue*>(jptrs[i]));
  }
  torch::IValue output = [&]() {
    if (jis_train) {
      return module_ptr->get_method(method_name)(std::move(inputs));
    }
    // disable autograd
    JITCallGuard guard;
#ifdef USE_CUDA
    if (jinference_separate_cuda_stream && torch::cuda::is_available()) {
      c10::cuda::CUDAStream stream = c10::cuda::getStreamFromPool();
      c10::cuda::CUDAStreamGuard stream_guard(stream);
      return module_ptr->get_method(method_name)(std::move(inputs));
    }
#endif
    return module_ptr->get_method(method_name)(std::move(inputs));
  }();
  const auto* result_ptr = new torch::IValue(std::move(output));
  return reinterpret_cast<uintptr_t>(result_ptr);
  API_END_RETURN()
}

JNIEXPORT void JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_torchDeleteModule(
    JNIEnv* env, jobject jthis, jlong jhandle) {
  API_BEGIN()
  auto* module_ptr = reinterpret_cast<torch::jit::script::Module*>(jhandle);
  delete module_ptr;
  API_END()
}

JNIEXPORT void JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleSave(
    JNIEnv* env, jobject jthis, jlong jhandle, jstring jpath) {
  API_BEGIN()
  auto* module_ptr = reinterpret_cast<torch::jit::script::Module*>(jhandle);
#if defined(__ANDROID__)
  env->ThrowNew(ENGINE_EXCEPTION_CLASS, "This kind of mode is not supported on Android");
  return;
#endif
  module_ptr->save(djl::utils::jni::GetStringFromJString(env, jpath));
  API_END()
}

JNIEXPORT jlongArray JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleGetParams(
    JNIEnv* env, jobject jthis, jlong jhandle) {
  API_BEGIN()
  auto* module_ptr = reinterpret_cast<torch::jit::script::Module*>(jhandle);
  std::vector<jlong> jptrs;
  for (const auto& tensor : module_ptr->parameters()) {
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
  auto* module_ptr = reinterpret_cast<torch::jit::script::Module*>(jhandle);
  std::vector<std::string> jptrs;
  for (const auto& named_tensor : module_ptr->named_parameters()) {
    jptrs.push_back(named_tensor.name);
  }
  return djl::utils::jni::GetStringArrayFromVec(env, jptrs);
  API_END_RETURN()
}

JNIEXPORT jobjectArray JNICALL Java_ai_djl_pytorch_jni_PyTorchLibrary_moduleGetMethodNames(
    JNIEnv* env, jobject jthis, jlong jhandle) {
  API_BEGIN()
  auto* module_ptr = reinterpret_cast<torch::jit::script::Module*>(jhandle);
  std::vector<std::string> jptrs;
  for (const auto& method : module_ptr->get_methods()) {
    jptrs.push_back(method.name());
  }
  return djl::utils::jni::GetStringArrayFromVec(env, jptrs);
  API_END_RETURN()
}
