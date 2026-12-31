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

import ai.djl.inference.streaming.ChunkedBytesSupplier;
import ai.djl.modality.Input;
import ai.djl.modality.Output;
import ai.djl.ndarray.BytesSupplier;
import ai.djl.util.Utils;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.io.Reader;
import java.io.UnsupportedEncodingException;
import java.net.HttpURLConnection;
import java.net.MalformedURLException;
import java.net.URL;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;

/** A client used to connect to remote model server. */
public final class RpcClient {

    private static final Logger logger = LoggerFactory.getLogger(RpcClient.class);
    // Arguments allowed to become outbound HTTP headers. Each must also be in
    // Artifact.UNTRUSTED_KEYS so only the application, never a model's metadata, can set it.
    static final Set<String> HEADER_ALLOWLIST =
            new HashSet<>(
                    Arrays.asList(
                            "authorization",
                            "x-api-key",
                            "x-goog-api-key",
                            "cookie",
                            "proxy-authorization",
                            "openai-organization",
                            "openai-project",
                            "openai-beta",
                            "accept",
                            "api-key",
                            "anthropic-version",
                            "anthropic-beta",
                            "user-agent",
                            "x-request-id"));

    // Keys getClient() or the model loader consumes; skipped without a warning.
    private static final Set<String> NON_HEADER_KEYS =
            new HashSet<>(
                    Arrays.asList(
                            "engine",
                            "translatorfactory",
                            "translator",
                            "model_name",
                            "artifact_id",
                            "application",
                            "task",
                            "djl_rpc_uri",
                            "method",
                            "api_key",
                            "content-type"));

    private URL url;
    private String method;
    private Map<CaseInsensitiveKey, String> headers;

    private RpcClient(URL url, String method, Map<CaseInsensitiveKey, String> headers) {
        this.url = url;
        this.method = method;
        this.headers = headers;
    }

    /**
     * Returns a new {@code Client} instance from criteria arguments.
     *
     * @param arguments the criteria arguments.
     * @return a new {@code Client} instance
     * @throws MalformedURLException if url is invalid
     */
    public static RpcClient getClient(Map<String, ?> arguments) throws MalformedURLException {
        Object uri = arguments.get("djl_rpc_uri");
        if (uri == null) {
            // Absent when a model named this factory and set the destination itself: both
            // Metadata.init and BaseModelLoader's serving.properties filter drop that key, leaving
            // the factory without one.
            throw new MalformedURLException("djl_rpc_uri is required.");
        }
        String url = uri.toString();
        // send() casts the connection to HttpURLConnection, so a non-http endpoint already failed
        // with a ClassCastException at the first predict; this refuses it where it is configured.
        requireHttpUrl(url);
        String method = getOrDefault(arguments, "method", "POST");
        String apiKey = getOrDefault(arguments, "api_key", null);
        String contentType = getOrDefault(arguments, "content-type", "application/json");
        Set<String> queryKeys = getQueryKeys(url);
        Map<CaseInsensitiveKey, String> httpHeaders = new ConcurrentHashMap<>();
        for (Map.Entry<String, ?> entry : arguments.entrySet()) {
            String key = entry.getKey();
            String value = entry.getValue().toString().trim();
            String lk = key.toLowerCase(Locale.ROOT);
            if (NON_HEADER_KEYS.contains(lk)) {
                continue;
            }
            if (!HEADER_ALLOWLIST.contains(lk)) {
                // A URL query parameter is already sent on the URL.
                if (!queryKeys.contains(lk)) {
                    logger.warn(
                            "Argument {} is not sent as an HTTP header; set it as an Input property"
                                    + " to send it.",
                            key);
                }
                continue;
            }
            httpHeaders.put(new CaseInsensitiveKey(key), value);
        }
        httpHeaders.put(new CaseInsensitiveKey("Content-Type"), contentType);
        // A header name assigned below belongs in Artifact.UNTRUSTED_KEYS too.
        String authHeader = "Authorization";
        // Scheme and host only: those are case-insensitive, a path is not.
        URL parsed = new URL(url);
        StringBuilder sb = new StringBuilder(parsed.getProtocol()).append("://");
        sb.append(parsed.getHost());
        if (parsed.getPort() != -1 && parsed.getPort() != parsed.getDefaultPort()) {
            // A port written out as the scheme's default names the same endpoint.
            sb.append(':').append(parsed.getPort());
        }
        String endpoint = sb.append('/').toString().toLowerCase(Locale.ROOT);
        if (endpoint.startsWith("https://generativelanguage.googleapis.com/")) {
            if (apiKey == null) {
                apiKey = Utils.getenv("GEMINI_API_KEY");
                if (apiKey == null) {
                    apiKey = Utils.getenv("GOOGLE_API_KEY");
                }
                if (apiKey == null) {
                    apiKey = Utils.getEnvOrSystemProperty("GENAI_API_KEY");
                }
            }
            if (!url.endsWith("/openai/chat/completions")) {
                authHeader = "x-goog-api-key";
            }
        } else if (endpoint.startsWith("https://api.anthropic.com/")) {
            if (apiKey == null) {
                apiKey = Utils.getEnvOrSystemProperty("ANTHROPIC_API_KEY");
                if (apiKey == null) {
                    apiKey = Utils.getEnvOrSystemProperty("GENAI_API_KEY");
                }
            }
            authHeader = "x-api-key";
        } else if (endpoint.startsWith("https://api.openai.com/")) {
            if (apiKey == null) {
                apiKey = Utils.getEnvOrSystemProperty("OPENAI_API_KEY");
                if (apiKey == null) {
                    apiKey = Utils.getEnvOrSystemProperty("GENAI_API_KEY");
                }
            }
            String org = Utils.getEnvOrSystemProperty("OPENAI_ORG_ID");
            if (org == null) {
                org = Utils.getEnvOrSystemProperty("OPENAI_ORGANIZATION");
            }
            if (org != null) {
                httpHeaders.put(new CaseInsensitiveKey("OpenAI-Organization"), org);
            }
            String project = Utils.getEnvOrSystemProperty("OPENAI_PROJECT");
            if (project != null) {
                httpHeaders.put(new CaseInsensitiveKey("OpenAI-Project"), project);
            }
        }
        if (apiKey != null) {
            if ("Authorization".equals(authHeader)) {
                httpHeaders.put(new CaseInsensitiveKey(authHeader), "Bearer " + apiKey);
            } else {
                httpHeaders.put(new CaseInsensitiveKey(authHeader), apiKey);
            }
        }
        return new RpcClient(new URL(url), method, httpHeaders);
    }

    /**
     * Sends request to remote server.
     *
     * @param input the input
     * @return the output
     * @throws IOException if connection failed
     */
    public Output send(Input input) throws IOException {
        if (Utils.isOfflineMode()) {
            throw new IOException("Offline mode is enabled.");
        }
        HttpURLConnection conn = (HttpURLConnection) url.openConnection();
        boolean isStream = false;
        try {
            conn.setRequestMethod(method);
            if ("POST".equals(method) || "PUT".equals(method)) {
                conn.setDoOutput(true);
            }
            Map<String, String> prop = input.getProperties();
            Map<CaseInsensitiveKey, String> reqHeaders = new ConcurrentHashMap<>(headers);
            for (Map.Entry<String, String> entry : prop.entrySet()) {
                reqHeaders.put(new CaseInsensitiveKey(entry.getKey()), entry.getValue());
            }
            for (Map.Entry<CaseInsensitiveKey, String> header : reqHeaders.entrySet()) {
                conn.addRequestProperty(header.getKey().key, header.getValue());
            }

            conn.connect();
            BytesSupplier content = input.getData();
            if (content != null) {
                try (OutputStream os = conn.getOutputStream()) {
                    os.write(content.getAsBytes());
                }
            }
            int code = conn.getResponseCode();
            Output out = new Output(code, conn.getResponseMessage());
            Map<String, List<String>> respHeaders = conn.getHeaderFields();
            for (Map.Entry<String, List<String>> entry : respHeaders.entrySet()) {
                String key = entry.getKey();
                String value = entry.getValue().get(0);
                if (key != null && value != null) {
                    value = value.toLowerCase(Locale.ROOT);
                    if ("content-type".equalsIgnoreCase(key)
                            && (value.startsWith("text/event-stream")
                                    || value.startsWith("application/jsonlines"))) {
                        isStream = true;
                    }
                    out.addProperty(key, value);
                }
            }
            if (code == 200) {
                if (isStream) {
                    ChunkedBytesSupplier cbs = new ChunkedBytesSupplier();
                    out.add(cbs);
                    CompletableFuture.supplyAsync(() -> handleStream(conn, cbs));
                } else {
                    try (InputStream is = conn.getInputStream()) {
                        out.add(Utils.toByteArray(is));
                    }
                }
            } else {
                try (InputStream is = conn.getErrorStream()) {
                    if (is != null) {
                        String error = Utils.toString(is);
                        out.add(error);
                        logger.warn("Failed to invoke model server: {}", error);
                    } else {
                        logger.warn("Failed to invoke model server, code: {}", code);
                    }
                }
            }
            return out;
        } finally {
            if (!isStream) {
                conn.disconnect();
            }
        }
    }

    /**
     * Verifies that the remote endpoint is an http(s) URL.
     *
     * @param url the configured endpoint
     * @throws MalformedURLException if the URL is not http or https
     */
    private static void requireHttpUrl(String url) throws MalformedURLException {
        String protocol = new URL(url).getProtocol();
        if (!"http".equalsIgnoreCase(protocol) && !"https".equalsIgnoreCase(protocol)) {
            throw new MalformedURLException("Unsupported djl_rpc_uri protocol: " + protocol);
        }
    }

    private static Set<String> getQueryKeys(String url) throws MalformedURLException {
        Set<String> keys = new HashSet<>();
        String query = new URL(url).getQuery();
        if (query == null || query.isEmpty()) {
            return keys;
        }
        for (String pair : query.split("&")) {
            String name = pair.split("=", 2)[0];
            try {
                keys.add(URLDecoder.decode(name, "UTF-8").toLowerCase(Locale.ROOT));
            } catch (UnsupportedEncodingException | IllegalArgumentException e) {
                keys.add(name.toLowerCase(Locale.ROOT));
            }
        }
        return keys;
    }

    private static String getOrDefault(Map<String, ?> arguments, String key, String def) {
        // Folded the way the header filter is: equalsIgnoreCase treats the dotless "ı" as "i", so a
        // key this read as api_key could pass a ROOT-lowercased filter.
        String wanted = key.toLowerCase(Locale.ROOT);
        for (Map.Entry<String, ?> entry : arguments.entrySet()) {
            if (entry.getKey().toLowerCase(Locale.ROOT).equals(wanted)) {
                return entry.getValue().toString();
            }
        }
        return def;
    }

    private static Void handleStream(HttpURLConnection conn, ChunkedBytesSupplier cbs) {
        BytesSupplier pendingChunk = null;
        try (Reader r = new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8);
                BufferedReader reader = new BufferedReader(r)) {
            String line;
            StringBuilder sb = new StringBuilder();
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("data: ")) {
                    if (sb.length() > 0) {
                        sb.append('\n');
                    }
                    sb.append(line.substring(6));
                } else if (line.startsWith("event: ")) {
                    // ignore
                    continue;
                } else if (!line.isEmpty()) {
                    // jsonlines
                    if (pendingChunk != null) {
                        cbs.appendContent(pendingChunk, false);
                    }
                    pendingChunk = BytesSupplier.wrap(line);
                } else if (sb.length() > 0) {
                    if (pendingChunk != null) {
                        cbs.appendContent(pendingChunk, false);
                    }
                    pendingChunk = BytesSupplier.wrap(sb.toString());
                    sb.setLength(0);
                }
            }
        } catch (IOException e) {
            logger.warn("Failed run inference.", e);
            cbs.appendContent(BytesSupplier.wrap("connection abort exceptionally"), false);
        } finally {
            if (pendingChunk == null) {
                pendingChunk = BytesSupplier.wrap(new byte[0]);
            }
            cbs.appendContent(pendingChunk, true);
            conn.disconnect();
        }
        return null;
    }

    static final class CaseInsensitiveKey {
        String key;

        public CaseInsensitiveKey(String key) {
            this.key = key;
        }

        /** {@inheritDoc} */
        @Override
        public boolean equals(Object o) {
            if (this == o) {
                return true;
            }
            if (!(o instanceof CaseInsensitiveKey)) {
                return false;
            }
            CaseInsensitiveKey header = (CaseInsensitiveKey) o;
            return key.equalsIgnoreCase(header.key);
        }

        /** {@inheritDoc} */
        @Override
        public int hashCode() {
            return Objects.hashCode(key.toLowerCase(Locale.ROOT));
        }
    }
}
