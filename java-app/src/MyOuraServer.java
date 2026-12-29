/*
 * MyOura - Java web UI server (JDK only, no Maven/Gradle, no third-party jars).
 *
 * Serves the static dashboard in ../web and reverse-proxies /api/v1/** to the
 * MyOura FastAPI backend, so the browser talks to one origin (no CORS needed).
 * Runs independently of the Streamlit dashboard.
 *
 *   java java-app/src/MyOuraServer.java            (JDK 17+)
 *
 * Environment:
 *   MYOURA_API   backend base URL        (default http://localhost:8000)
 *   MYOURA_PORT  UI port                 (default 8080)
 *   MYOURA_HOST  bind address            (default 127.0.0.1)
 *   MYOURA_WEB   static files directory  (default: ../web next to this file)
 */
import com.sun.net.httpserver.Headers;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.time.Duration;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.Executors;

public class MyOuraServer {

    static final int MAX_BODY = 64 * 1024;
    static final Set<String> HOP_HEADERS = Set.of("connection", "keep-alive", "transfer-encoding",
            "upgrade", "content-length", "host", "te", "trailer");
    static final Map<String, String> MIME = Map.of(
            "html", "text/html; charset=utf-8", "js", "text/javascript; charset=utf-8",
            "css", "text/css; charset=utf-8", "svg", "image/svg+xml", "png", "image/png",
            "json", "application/json");

    static String env(String k, String d) {
        String v = System.getenv(k);
        return v == null || v.isBlank() ? d : v;
    }

    public static void main(String[] args) throws Exception {
        String api = env("MYOURA_API", "http://localhost:8000").replaceAll("/+$", "");
        int port = Integer.parseInt(env("MYOURA_PORT", "8080"));
        String host = env("MYOURA_HOST", "127.0.0.1");
        Path web = Paths.get(env("MYOURA_WEB", locateWeb())).toAbsolutePath().normalize();
        if (!Files.isDirectory(web)) {
            System.err.println("Static directory not found: " + web + " (set MYOURA_WEB)");
            System.exit(1);
        }

        HttpClient client = HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1).connectTimeout(Duration.ofSeconds(3)).build();
        HttpServer server = HttpServer.create(new InetSocketAddress(host, port), 0);
        server.setExecutor(Executors.newFixedThreadPool(16));
        server.createContext("/api/", ex -> proxy(ex, client, api));
        server.createContext("/ui-health", ex -> send(ex, 200, "application/json",
                ("{\"ui\":\"java\",\"backend\":\"" + api + "\"}").getBytes(StandardCharsets.UTF_8)));
        server.createContext("/", ex -> serveStatic(ex, web));
        server.start();
        System.out.println("MyOura Java UI  http://" + host + ":" + port + "  ->  backend " + api);
    }

    /** Finds ../web relative to the source file, else ./java-app/web, else ./web. */
    static String locateWeb() {
        String[] candidates = {"java-app/web", "web", "../web"};
        for (String c : candidates) if (Files.isDirectory(Paths.get(c))) return c;
        return "java-app/web";
    }

    // ── static files ──────────────────────────────────────────────────────────
    static void serveStatic(HttpExchange ex, Path web) throws IOException {
        try (ex) {
            if (!ex.getRequestMethod().equals("GET") && !ex.getRequestMethod().equals("HEAD")) {
                send(ex, 405, "text/plain", "Method not allowed".getBytes());
                return;
            }
            String p = ex.getRequestURI().getPath();
            if (p.equals("/")) p = "/index.html";
            Path f = web.resolve(p.substring(1)).normalize();
            if (!f.startsWith(web) || !Files.isRegularFile(f)) {
                send(ex, 404, "text/plain", "Not found".getBytes());
                return;
            }
            String name = f.getFileName().toString();
            String ext = name.contains(".") ? name.substring(name.lastIndexOf('.') + 1) : "";
            ex.getResponseHeaders().set("Cache-Control", "no-cache");
            send(ex, 200, MIME.getOrDefault(ext, "application/octet-stream"), Files.readAllBytes(f));
        }
    }

    // ── reverse proxy ─────────────────────────────────────────────────────────
    static void proxy(HttpExchange ex, HttpClient client, String api) throws IOException {
        try (ex) {
            String method = ex.getRequestMethod();
            String path = ex.getRequestURI().getRawPath();
            if (!path.startsWith("/api/v1/") || path.contains("..")) {
                send(ex, 404, "application/json", "{\"detail\":\"Not found\"}".getBytes());
                return;
            }
            if (!method.equals("GET") && !method.equals("POST")) {
                send(ex, 405, "application/json", "{\"detail\":\"Method not allowed\"}".getBytes());
                return;
            }
            byte[] body = readLimited(ex.getRequestBody());
            if (body == null) {
                send(ex, 413, "application/json", "{\"detail\":\"Body too large\"}".getBytes());
                return;
            }
            String q = ex.getRequestURI().getRawQuery();
            HttpRequest.Builder rb = HttpRequest.newBuilder(URI.create(api + path + (q == null ? "" : "?" + q)))
                    .timeout(Duration.ofSeconds(60));
            String ct = ex.getRequestHeaders().getFirst("Content-Type");
            if (ct != null) rb.header("Content-Type", ct);
            rb.method(method, method.equals("POST")
                    ? HttpRequest.BodyPublishers.ofByteArray(body) : HttpRequest.BodyPublishers.noBody());
            try {
                HttpResponse<byte[]> r = client.send(rb.build(), HttpResponse.BodyHandlers.ofByteArray());
                Headers out = ex.getResponseHeaders();
                r.headers().map().forEach((k, v) -> {
                    if (!HOP_HEADERS.contains(k.toLowerCase()) && !k.startsWith(":")) out.put(k, v);
                });
                send(ex, r.statusCode(), null, r.body());
            } catch (InterruptedException ie) {
                Thread.currentThread().interrupt();
                send(ex, 500, "application/json", "{\"detail\":\"Interrupted\"}".getBytes());
            } catch (IOException ce) {
                send(ex, 502, "application/json",
                        ("{\"detail\":\"MyOura backend unreachable at " + api
                                + ". Start it with: python main.py api\"}").getBytes(StandardCharsets.UTF_8));
            }
        }
    }

    static byte[] readLimited(InputStream in) throws IOException {
        byte[] data = in.readNBytes(MAX_BODY + 1);
        return data.length > MAX_BODY ? null : data;
    }

    static void send(HttpExchange ex, int status, String type, byte[] body) throws IOException {
        if (type != null) ex.getResponseHeaders().set("Content-Type", type);
        ex.getResponseHeaders().set("X-Content-Type-Options", "nosniff");
        ex.sendResponseHeaders(status, ex.getRequestMethod().equals("HEAD") ? -1 : body.length);
        if (!ex.getRequestMethod().equals("HEAD")) {
            try (OutputStream os = ex.getResponseBody()) { os.write(body); }
        }
    }
}
