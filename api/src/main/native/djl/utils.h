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

#ifndef DJL_UTILS_H
#define DJL_UTILS_H

#include <cstdint>
#include <jni.h>
#include <vector>
#include <string>

namespace djl {
namespace utils {
namespace jni {

static constexpr const jint RELEASE_MODE = JNI_ABORT;
static constexpr const jlong NULL_PTR = 0;

// JNI's own string functions (NewStringUTF, GetStringUTFChars) use modified UTF-8, which encodes NUL and
// characters outside the BMP differently from standard UTF-8. Strings are converted with java.lang.String
// and StandardCharsets.UTF_8 instead. The classes, methods and charset are looked up once per native library.
struct StringReflection {
  jclass string_class;
  jmethodID getbytes_method;
  jmethodID ctor;
  jobject utf8_charset;
};

inline const StringReflection& GetStringReflection(JNIEnv* env) {
  // function-local static: initialized once, thread safe since C++11
  static const StringReflection reflection = [env]() {
    StringReflection r{};
    jclass string_class = env->FindClass("java/lang/String");
    r.string_class = (jclass) env->NewGlobalRef(string_class);
    env->DeleteLocalRef(string_class);
    r.getbytes_method = env->GetMethodID(r.string_class, "getBytes", "(Ljava/nio/charset/Charset;)[B");
    r.ctor = env->GetMethodID(r.string_class, "<init>", "([BLjava/nio/charset/Charset;)V");

    jclass charsets_class = env->FindClass("java/nio/charset/StandardCharsets");
    jfieldID utf8_field = env->GetStaticFieldID(charsets_class, "UTF_8", "Ljava/nio/charset/Charset;");
    jobject utf8_charset = env->GetStaticObjectField(charsets_class, utf8_field);
    r.utf8_charset = env->NewGlobalRef(utf8_charset);
    env->DeleteLocalRef(utf8_charset);
    env->DeleteLocalRef(charsets_class);
    return r;
  }();
  return reflection;
}

inline std::string GetStringFromJString(JNIEnv* env, jstring jstr) {
  if (jstr == nullptr) {
    return std::string();
  }

  const StringReflection& reflection = GetStringReflection(env);
  const jbyteArray jbytes =
      (jbyteArray) env->CallObjectMethod(jstr, reflection.getbytes_method, reflection.utf8_charset);

  const jsize length = env->GetArrayLength(jbytes);
  std::string str(length, '\0');
  env->GetByteArrayRegion(jbytes, 0, length, reinterpret_cast<jbyte*>(&str[0]));
  env->DeleteLocalRef(jbytes);
  return str;
}

// Creates a java.lang.String from standard UTF-8, including NUL and characters outside the BMP.
// Use this instead of NewStringUTF for any text that is not known to be ASCII.
// Returns nullptr with a Java exception pending (such as OutOfMemoryError) if the string cannot be created.
inline jstring GetJStringFromString(JNIEnv* env, const std::string& str) {
  const StringReflection& reflection = GetStringReflection(env);
  const auto len = static_cast<jsize>(str.length());
  jbyteArray jbytes = env->NewByteArray(len);
  if (jbytes == nullptr) {
    return nullptr;
  }
  env->SetByteArrayRegion(jbytes, 0, len, reinterpret_cast<const jbyte*>(str.data()));
  auto jstr = (jstring) env->NewObject(reflection.string_class, reflection.ctor, jbytes, reflection.utf8_charset);
  env->DeleteLocalRef(jbytes);
  return jstr;
}

template<typename T>
inline std::vector<T> GetObjectVecFromJHandles(JNIEnv* env, jlongArray jhandles) {
  jsize length = env->GetArrayLength(jhandles);
  jlong* jptrs = env->GetLongArrayElements(jhandles, JNI_FALSE);
  std::vector<T> vec;
  vec.reserve(length);
  for (size_t i = 0; i < length; ++i) {
    vec.emplace_back(*(reinterpret_cast<T*>(jptrs[i])));
  }
  env->ReleaseLongArrayElements(jhandles, jptrs, RELEASE_MODE);
  return std::move(vec);
}

template<typename T1, typename T2>
inline jlongArray GetPtrArrayFromContainer(JNIEnv* env, T1 list) {
  size_t len = list.size();
  jlongArray jarray = env->NewLongArray(len);
  std::vector<jlong> jptrs;
  jptrs.resize(len);
  for (size_t i = 0; i < len; ++i) {
    const auto* element_ptr = new T2(list[i]);
    jptrs[i] = reinterpret_cast<uintptr_t>(element_ptr);
  }
  env->SetLongArrayRegion(jarray, 0, len, jptrs.data());
  return jarray;
}

inline std::vector<int64_t> GetVecFromJLongArray(JNIEnv* env, jlongArray jarray) {
  jlong* jarr = env->GetLongArrayElements(jarray, JNI_FALSE);
  jsize length = env->GetArrayLength(jarray);
  std::vector<int64_t> vec(jarr, jarr + length);
  env->ReleaseLongArrayElements(jarray, jarr, RELEASE_MODE);
  return std::move(vec);
}

inline std::vector<int32_t> GetVecFromJIntArray(JNIEnv* env, jintArray jarray) {
  jint* jarr = env->GetIntArrayElements(jarray, JNI_FALSE);
  jsize length = env->GetArrayLength(jarray);
  std::vector <int32_t> vec(jarr, jarr + length);
  env->ReleaseIntArrayElements(jarray, jarr, RELEASE_MODE);
  return std::move(vec);
}

inline std::vector<float> GetVecFromJFloatArray(JNIEnv* env, jfloatArray jarray) {
  jfloat* jarr = env->GetFloatArrayElements(jarray, JNI_FALSE);
  jsize length = env->GetArrayLength(jarray);
  std::vector<float> vec(jarr, jarr + length);
  env->ReleaseFloatArrayElements(jarray, jarr, RELEASE_MODE);
  return std::move(vec);
}

inline std::vector<std::string> GetVecFromJStringArray(JNIEnv* env, jobjectArray array) {
  std::vector <std::string> vec;
  jsize len = env->GetArrayLength(array);
  vec.reserve(len);
  for (int i = 0; i < len; ++i) {
    vec.emplace_back(djl::utils::jni::GetStringFromJString(
            env, (jstring) env->GetObjectArrayElement(array, i)));
  }
  return std::move(vec);
}

// String[]
inline jobjectArray GetStringArrayFromVec(JNIEnv* env, const std::vector <std::string> &vec) {
  const StringReflection& reflection = GetStringReflection(env);
  jobjectArray array = env->NewObjectArray(vec.size(), reflection.string_class, nullptr);
  if (array == nullptr) {
    return nullptr;
  }

  for (int i = 0; i < vec.size(); ++i) {
    jstring jstr = GetJStringFromString(env, vec[i]);
    if (jstr == nullptr) {
      env->DeleteLocalRef(array);
      return nullptr;
    }
    env->SetObjectArrayElement(array, i, jstr);
    env->DeleteLocalRef(jstr);
  }
  return array;
}

inline jintArray GetIntArrayFromVec(JNIEnv* env, const std::vector<int> &vec) {
  jintArray array = env->NewIntArray(vec.size());
  env->SetIntArrayRegion(array, 0, vec.size(), reinterpret_cast<const jint*>(vec.data()));
  return array;
}

inline jlongArray GetLongArrayFromVec(JNIEnv* env, const std::vector<size_t> &vec) {
    jlongArray array = env->NewLongArray(vec.size());
    env->SetLongArrayRegion(array, 0, vec.size(), reinterpret_cast<const jlong*>(vec.data()));
    return array;
}

inline jobjectArray Get2DIntArrayFrom2DVec(JNIEnv* env, const std::vector<std::vector<int>> &vec) {
  jobjectArray array = env->NewObjectArray(vec.size(), env->FindClass("[I"), nullptr);
  for (size_t i = 0; i < vec.size(); ++i) {
    env->SetObjectArrayElement(array, i, djl::utils::jni::GetIntArrayFromVec(env, vec[i]));
  }
  return array;
}

inline jobjectArray Get2DLongArrayFrom2DVec(JNIEnv* env, const std::vector<std::vector<size_t>> &vec) {
    jobjectArray array = env->NewObjectArray(vec.size(), env->FindClass("[J"), nullptr);
    for (size_t i = 0; i < vec.size(); ++i) {
        env->SetObjectArrayElement(array, i, djl::utils::jni::GetLongArrayFromVec(env, vec[i]));
    }
    return array;
}

inline std::vector<std::vector<size_t>> Get2DVecFrom2DLongArray(JNIEnv* env, jobjectArray array) {
    std::vector <std::vector<size_t>> vec;
    jsize len = env->GetArrayLength(array);
    vec.reserve(len);
    for (int i = 0; i < len; ++i) {
        auto long_array = (jlongArray) env->GetObjectArrayElement(array, i);
        jlong* jarr = env->GetLongArrayElements(long_array, JNI_FALSE);
        std::vector<size_t> temp;
        temp.reserve(env->GetArrayLength(long_array));
        for (size_t j = 0; j < env->GetArrayLength(long_array); ++j) {
            temp.emplace_back(jarr[j]);
        }
        vec.emplace_back(temp);
        env->ReleaseLongArrayElements(long_array, jarr, RELEASE_MODE);
    }
    return vec;
}

// String[][]
inline jobjectArray Get2DStringArrayFrom2DVec(JNIEnv* env, const std::vector<std::vector<std::string>> &vec) {
  jobjectArray array = env->NewObjectArray(vec.size(), env->FindClass("[Ljava/lang/String;"), nullptr);
  if (array == nullptr) {
    return nullptr;
  }
  for (int i = 0; i < vec.size(); ++i) {
    jobjectArray inner = GetStringArrayFromVec(env, vec[i]);
    if (inner == nullptr) {
      env->DeleteLocalRef(array);
      return nullptr;
    }
    env->SetObjectArrayElement(array, i, inner);
    env->DeleteLocalRef(inner);
  }
  return array;
}

} // namespace jni
} // namespace utils
} // namespace djl

#endif //DJL_UTILS_H
