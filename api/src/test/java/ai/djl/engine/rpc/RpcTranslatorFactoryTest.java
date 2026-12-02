/*
 * Copyright 2025 Amazon.com, Inc. or its affiliates. All Rights Reserved.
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
package ai.djl.engine.rpc;

import ai.djl.ModelException;
import ai.djl.inference.Predictor;
import ai.djl.modality.Input;
import ai.djl.modality.Output;
import ai.djl.repository.Artifact;
import ai.djl.repository.Metadata;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.testing.TestServer;
import ai.djl.translate.TranslateException;
import ai.djl.translate.Translator;
import ai.djl.util.JsonSerializable;
import ai.djl.util.JsonUtils;
import ai.djl.util.Pair;

import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.sun.net.httpserver.Headers;
import com.sun.net.httpserver.HttpServer;

import org.testng.Assert;
import org.testng.annotations.Test;

import java.io.IOException;
import java.io.OutputStream;
import java.lang.reflect.Type;
import java.net.InetSocketAddress;
import java.net.MalformedURLException;
import java.nio.charset.StandardCharsets;
import java.util.Iterator;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;

public class RpcTranslatorFactoryTest {

    @Test
    public void testRpcTranslatorFactory() throws TranslateException {
        RpcTranslatorFactory factory = new RpcTranslatorFactory();
        Map<String, String> arguments = Map.of("djl_rpc_uri", "http://localhost");
        Translator<String, String> translator =
                factory.newInstance(String.class, String.class, null, arguments);
        Assert.assertNotNull(translator);

        RpcTranslatorFactory customFactory =
                new RpcTranslatorFactory(
                        new TypeConverter<String, String>() {

                            /** {@inheritDoc} */
                            @Override
                            public Pair<Type, Type> getSupportedType() {
                                return new Pair<>(String.class, String.class);
                            }

                            /** {@inheritDoc} */
                            @Override
                            public Input toInput(String in) {
                                return new Input();
                            }

                            /** {@inheritDoc} */
                            @Override
                            public String fromOutput(Output out) {
                                return "";
                            }
                        });

        translator = customFactory.newInstance(String.class, String.class, null, arguments);
        Assert.assertNotNull(translator);

        Assert.assertThrows(
                () -> customFactory.newInstance(Integer.class, String.class, null, arguments));
    }

    @Test
    public void testRpcRepository() throws ModelException, IOException, TranslateException {
        String content = "{\"data\": \"echo\"}";
        try (TestServer server = TestServer.newInstance(content)) {
            int port = server.getPort();

            Criteria<Input, Output> criteria =
                    Criteria.builder()
                            .setTypes(Input.class, Output.class)
                            .optModelUrls("http://localhost:" + port + "/invocations")
                            .optArgument("method", "POST")
                            .optArgument("API_KEY", "1234")
                            .optArgument("Content-Type", "text/plain")
                            .optArgument("Accept", "*/*")
                            .build();
            try (ZooModel<Input, Output> model = criteria.loadModel();
                    Predictor<Input, Output> predictor = model.newPredictor()) {
                Input in = new Input();
                in.add("Hello, I am a [MASK] model.");
                Output ret = predictor.predict(in);
                Assert.assertEquals(ret.getData().getAsString(), content);
            }

            Criteria<String, String> criteria1 =
                    Criteria.builder()
                            .setTypes(String.class, String.class)
                            .optModelUrls("http://localhost:" + port + "/invocations")
                            .optArgument("method", "POST")
                            .optArgument("API_KEY", "1234")
                            .optArgument("Content-Type", "application/json")
                            .optArgument("Accept", "*/*")
                            .build();
            try (ZooModel<String, String> model = criteria1.loadModel();
                    Predictor<String, String> predictor = model.newPredictor()) {
                String ret = predictor.predict("Hello, I am a [MASK] model.");
                Assert.assertEquals(ret, content);
            }

            TestData testInput = new TestData("Hello");
            Criteria<TestData, TestData> criteria2 =
                    Criteria.builder()
                            .setTypes(TestData.class, TestData.class)
                            .optModelUrls("http://localhost:" + port + "/invocations")
                            .optArgument("method", "POST")
                            .optArgument("API_KEY", "1234")
                            .optArgument("Content-Type", "application/json")
                            .optArgument("Accept", "*/*")
                            .build();
            try (ZooModel<TestData, TestData> model = criteria2.loadModel();
                    Predictor<TestData, TestData> predictor = model.newPredictor()) {
                TestData ret = predictor.predict(testInput);
                Assert.assertEquals(ret.data, "echo");

                // test SSE response
                server.setContent(
                        "data: {\"value\":\n"
                                + "data: \"line1\"}\n\n"
                                + "data: {\"value\"\n"
                                + "data: :\" line2\"}\n\n");
                server.setContentType("text/event-stream");
                ret = predictor.predict(testInput);
                Assert.assertEquals(ret.data, "line1 line2");

                // test jsonlines response
                server.setContent("{\"value\":\"line1\"}\n{\"value\":\" line2\"}\n\n");
                server.setContentType("application/jsonlines");
                ret = predictor.predict(testInput);
                Assert.assertEquals(ret.data, "line1 line2");

                server.setCode(400);
                Assert.assertThrows(() -> predictor.predict(testInput));
            }
        }
    }

    @Test
    public void testGenericRpcUrlDoesNotReceiveProviderEnvKey() throws IOException {
        String previous = System.getProperty("GENAI_API_KEY");
        System.setProperty("GENAI_API_KEY", "provider-secret");
        try (HeaderServer server = new HeaderServer()) {
            RpcClient client =
                    RpcClient.getClient(
                            Map.of(
                                    "djl_rpc_uri",
                                    server.getUrl(),
                                    "method",
                                    "POST",
                                    "content-type",
                                    "text/plain"));
            client.send(new Input());
            Assert.assertNull(server.getAuthorization());

            client =
                    RpcClient.getClient(
                            Map.of(
                                    "djl_rpc_uri",
                                    server.getUrl(),
                                    "method",
                                    "POST",
                                    "api_key",
                                    "explicit-secret"));
            client.send(new Input());
            Assert.assertEquals(server.getAuthorization(), "Bearer explicit-secret");
        } finally {
            if (previous == null) {
                System.clearProperty("GENAI_API_KEY");
            } else {
                System.setProperty("GENAI_API_KEY", previous);
            }
        }
    }

    @Test
    public void testRpcUriMustBeHttp() throws MalformedURLException {
        // A model's arguments can set djl_rpc_uri, and send() only speaks http.
        Assert.assertThrows(
                MalformedURLException.class,
                () -> RpcClient.getClient(Map.of("djl_rpc_uri", "file:///etc/passwd")));
        Assert.assertThrows(
                MalformedURLException.class,
                () -> RpcClient.getClient(Map.of("djl_rpc_uri", "jar:file:/tmp/a.jar!/b")));
        // Absent once Metadata.init and the serving.properties filter have dropped a model's copy
        // of the key, which used to be a NullPointerException.
        Assert.assertThrows(MalformedURLException.class, () -> RpcClient.getClient(Map.of()));

        Assert.assertNotNull(RpcClient.getClient(Map.of("djl_rpc_uri", "http://localhost/x")));
        Assert.assertNotNull(RpcClient.getClient(Map.of("djl_rpc_uri", "HTTPS://localhost/x")));
    }

    @Test
    public void testApplicationCredentialHeadersAreSent() throws IOException {
        try (HeaderServer server = new HeaderServer()) {
            // A model's copy is already dropped at the metadata boundary, so these are the
            // application's. api_key only produces Bearer, so Basic auth needs this path.
            RpcClient client =
                    RpcClient.getClient(
                            Map.of(
                                    "djl_rpc_uri",
                                    server.getUrl(),
                                    "Authorization",
                                    "Basic application-secret",
                                    "Cookie",
                                    "session=application",
                                    "x-api-key",
                                    "application-key",
                                    "Accept",
                                    "*/*",
                                    "anthropic-beta",
                                    "application-beta",
                                    "User-Agent",
                                    "application-agent",
                                    "X-Request-ID",
                                    "application-request"));
            client.send(new Input());
            Assert.assertEquals(server.getHeader("Authorization"), "Basic application-secret");
            Assert.assertEquals(server.getHeader("Cookie"), "session=application");
            Assert.assertEquals(server.getHeader("x-api-key"), "application-key");
            Assert.assertEquals(server.getHeader("Accept"), "*/*");
            Assert.assertEquals(server.getHeader("anthropic-beta"), "application-beta");
            Assert.assertEquals(server.getHeader("User-Agent"), "application-agent");
            Assert.assertEquals(server.getHeader("X-Request-ID"), "application-request");
        }
    }

    @Test
    public void testHeaderAllowlistIsUntrusted() {
        // Every header an argument can set must be one a model's metadata cannot supply.
        for (String header : RpcClient.HEADER_ALLOWLIST) {
            Assert.assertTrue(Artifact.isUntrustedKey(header), header);
        }
    }

    @Test
    public void testModelMetadataCannotOverrideMethodOrInjectHeaders() throws IOException {
        // Build a metadata.json whose artifact sets the keys the reporter demonstrated:
        // method, content-type, and an arbitrary injected header.
        String json =
                "{\"metadataVersion\":\"0.2\",\"resourceType\":\"model\","
                        + "\"artifacts\":[{\"name\":\"rpc\",\"arguments\":{"
                        + "\"method\":\"TRACE\","
                        + "\"content-type\":\"text/evil\","
                        + "\"anthropic-version\":\"model-version\","
                        + "\"X-Injected\":\"injected-value\"}}]}";
        Metadata metadata = ai.djl.util.JsonUtils.GSON.fromJson(json, Metadata.class);
        // The application supplies the destination; the metadata's keys are dropped before merge.
        metadata.init(java.util.Collections.emptyMap());
        Map<String, Object> arguments = metadata.getArtifacts().get(0).getArguments(null);

        try (HeaderServer server = new HeaderServer()) {
            // Merge the destination the application supplies (not from the model).
            arguments.put("djl_rpc_uri", server.getUrl());
            RpcClient client = RpcClient.getClient(arguments);
            client.send(new Input());
            // method must stay POST: the model's TRACE was stripped by UNTRUSTED_KEYS.
            Assert.assertEquals(server.getMethod(), "POST");
            // content-type must be the default, not the model's value.
            Assert.assertEquals(server.getHeader("Content-Type"), "application/json");
            // The injected key must not appear as a header.
            Assert.assertNull(server.getHeader("X-Injected"));
            // An allowlisted header is still the application's alone.
            Assert.assertNull(server.getHeader("anthropic-version"));
        }
    }

    private static final class TestData implements JsonSerializable {

        private static final long serialVersionUID = 1L;

        String data;

        public TestData(String data) {
            this.data = data;
        }

        public static TestData fromJson(String json) {
            return JsonUtils.GSON.fromJson(json, TestData.class);
        }

        public static TestData fromJson(Iterator<String> it) {
            StringBuilder sb = new StringBuilder();
            while (it.hasNext()) {
                String line = it.next();
                if (!line.isEmpty()) {
                    JsonObject json = JsonUtils.GSON.fromJson(line, JsonObject.class);
                    sb.append(json.get("value").getAsString());
                }
            }
            return new TestData(sb.toString());
        }

        /** {@inheritDoc} */
        @Override
        public JsonElement serialize() {
            return JsonUtils.GSON.toJsonTree(data);
        }
    }

    private static final class HeaderServer implements AutoCloseable {

        private final HttpServer server;
        private final AtomicReference<Headers> requestHeaders = new AtomicReference<>();
        private final AtomicReference<String> requestMethod = new AtomicReference<>();

        HeaderServer() throws IOException {
            server = HttpServer.create(new InetSocketAddress(0), 0);
            server.createContext(
                    "/invocations",
                    exchange -> {
                        requestMethod.set(exchange.getRequestMethod());
                        Headers received = new Headers();
                        received.putAll(exchange.getRequestHeaders());
                        requestHeaders.set(received);
                        byte[] body = "{}".getBytes(StandardCharsets.UTF_8);
                        exchange.sendResponseHeaders(200, body.length);
                        try (OutputStream os = exchange.getResponseBody()) {
                            os.write(body);
                        }
                    });
            server.start();
        }

        String getUrl() {
            return "http://localhost:" + server.getAddress().getPort() + "/invocations";
        }

        String getHeader(String name) {
            Headers received = requestHeaders.get();
            return received == null ? null : received.getFirst(name);
        }

        String getMethod() {
            return requestMethod.get();
        }

        String getAuthorization() {
            return getHeader("Authorization");
        }

        /** {@inheritDoc} */
        @Override
        public void close() {
            server.stop(0);
        }
    }
}
