// g4-server: loads Gemma-4 26B-A4B once and serves an OpenAI-compatible chat endpoint.
//   g4-server [--host 127.0.0.1] [--port 8085] [model options as in g4: --threads --ctx --gpu-experts --vram-reserve MB ...]
//
//   POST /v1/chat/completions  {"messages":[...], "max_tokens":N, "temperature":T, "top_p":P, "top_k":K,
//                               "seed":S, "stream":bool}
//   GET  /health
//   POST /v1/reset             drop the prefix cache
// Responses carry a "timings" object (ttft_ms, decode_tok_s, reused/prefilled prompt tokens).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <string>

#include "engine/core/timer.h"
#include "engine/models/gemma4_26b/model.h"
#include "engine/models/gemma4_26b/session.h"
#include "engine/models/gemma4_26b/tokenizer.h"
#include "engine/server/http.h"
#include "engine/server/json.h"

namespace json = engine::json;

static std::string timings_json(const g4::GenStats& st) {
  char buf[512];
  std::snprintf(buf, sizeof(buf),
                "{\"ttft_ms\":%.1f,\"decode_ms\":%.1f,\"decode_tok_s\":%.2f,\"prompt_tokens\":%d,"
                "\"reused_tokens\":%d,\"prefilled_tokens\":%d,\"generated_tokens\":%d}",
                st.ttft_ms, st.decode_ms, st.gen_tokens > 1 ? (st.gen_tokens - 1) * 1000.0 / st.decode_ms : 0.0,
                st.prompt_tokens, st.reused_tokens, st.prefilled_tokens, st.gen_tokens);
  return buf;
}

static double free_vram_mb() {
  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  return free_b / 1048576.0;
}

static std::string usage_json(const g4::GenStats& st) {
  return "{\"prompt_tokens\":" + std::to_string(st.prompt_tokens) +
         ",\"completion_tokens\":" + std::to_string(st.gen_tokens) +
         ",\"total_tokens\":" + std::to_string(st.prompt_tokens + st.gen_tokens) + "}";
}

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  std::string dir = std::string(std::getenv("HOME")) + "/models/gemma4-26b/engine";
  std::string host = "127.0.0.1";
  int port = 8085;
  g4::ModelOptions opt;
  std::string drafter = "auto";  // auto: MODEL_DIR/drafter_qat if present; none: plain decoding; else a path base
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
    if (a == "--host") host = next();
    else if (a == "--port") port = std::atoi(next().c_str());
    else if (a == "--model-dir") dir = next();
    else if (a == "--threads") opt.cpu_threads = std::atoi(next().c_str());
    else if (a == "--ctx") opt.max_ctx = std::atoi(next().c_str());
    else if (a == "--gpu-experts") opt.gpu_experts = std::atoi(next().c_str());
    else if (a == "--kv-fp8") opt.kv_fp8 = true;
    else if (a == "--adaptive") opt.adaptive_experts = std::atoi(next().c_str());
    else if (a == "--adaptive-uploads") opt.adaptive_uploads = std::atoi(next().c_str());
    else if (a == "--global-kv") opt.global_kv = std::atoi(next().c_str());
    else if (a == "--vram-reserve") opt.vram_reserve = size_t(std::atoi(next().c_str())) << 20;  // MB
    else if (a == "--staging") opt.staging_slots = std::atoi(next().c_str());
    else if (a == "--pinned") opt.pinned_experts = std::atoi(next().c_str());
    else if (a == "--host-reserve") opt.host_reserve = size_t(std::atoi(next().c_str())) << 20;  // MB
    else if (a == "--no-fuse") opt.fused = false;
    else if (a == "--prefill-super") opt.prefill_super = std::atoi(next().c_str());
    else if (a == "--no-graph") opt.use_graph = false;
    else if (a == "--drafter") drafter = next();
    else if (a == "--spec-k") opt.spec_k = std::atoi(next().c_str());
    else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
  }

  double t0 = engine::now_ms();
  g4::Tokenizer tok(dir + "/tokenizer.bin");
  opt.weights_dir = dir;
  opt.drafter = g4::resolve_drafter(drafter, dir);
  g4::Model model(opt);
  g4::Session session(model, tok);
  {  // warm-up: capture the decode graph and touch every kernel once so the first request is not slow
    // (the adaptive expert cache does not learn from it: a fresh server behaves like a fresh CLI run)
    model.set_adaptive(false);
    auto ids = tok.encode(g4::Session::render({{"user", "Hi"}}));
    session.generate(ids, g4::GenParams{4}, [](const std::string&) { return true; });
    session.reset();
    model.set_adaptive(true);
  }
  std::fprintf(stderr, "ready in %.1f s, free VRAM after warm-up %.0f MB\n", (engine::now_ms() - t0) / 1000,
               free_vram_mb());

  engine::http::Server server(host, port);
  server.route("GET", "/health", [](const engine::http::Request&, engine::http::Response& r) {
    r.send(200, "application/json", "{\"status\":\"ok\"}\n");
  });
  server.route("POST", "/v1/reset", [&](const engine::http::Request&, engine::http::Response& r) {
    session.reset();
    r.send(200, "application/json", "{\"status\":\"reset\"}\n");
  });
  server.route("POST", "/v1/tokenize", [&](const engine::http::Request& req, engine::http::Response& r) {
    // {"text": "..."} -> number of tokens of the text rendered as one user turn (chat template included)
    json::Value body = json::parse(req.body);
    const auto ids = tok.encode(g4::Session::render({{"user", body.get_string("text")}}));
    r.send(200, "application/json", "{\"prompt_tokens\":" + std::to_string(ids.size()) + "}\n");
  });
  server.route("POST", "/v1/chat/completions", [&](const engine::http::Request& req, engine::http::Response& r) {
    json::Value body = json::parse(req.body);
    std::vector<g4::ChatMessage> msgs;
    for (const auto& m : body["messages"].arr) {
      std::string content;
      const json::Value& c = m["content"];
      if (c.is_string()) {
        content = c.str;
      } else if (c.is_array()) {  // [{"type":"text","text":...}, ...]
        for (const auto& part : c.arr)
          if (part.get_string("type") == "text") content += part.get_string("text");
      }
      msgs.push_back({m.get_string("role", "user"), content});
    }
    if (msgs.empty()) throw std::runtime_error("messages is empty");
    g4::GenParams p;
    p.max_new = static_cast<int>(body.get_number("max_tokens", body.get_number("max_completion_tokens", 512)));
    p.temperature = static_cast<float>(body.get_number("temperature", 0.0));
    p.top_p = static_cast<float>(body.get_number("top_p", 0.95));
    p.top_k = static_cast<int>(body.get_number("top_k", 64));
    p.seed = static_cast<uint64_t>(body.get_number("seed", 0));
    const bool stream = body.get_bool("stream", false);
    const std::string id = "chatcmpl-" + std::to_string(std::time(nullptr));
    auto ids = tok.encode(g4::Session::render(msgs));

    if (stream) {
      r.begin_stream("text/event-stream");
      auto chunk = [&](const std::string& delta_json, const std::string& finish) {
        return "data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"model\":\"gemma-4-26b-a4b-it\"," +
               "\"choices\":[{\"index\":0,\"delta\":" + delta_json + ",\"finish_reason\":" + finish + "}]}\n\n";
      };
      r.write(chunk("{\"role\":\"assistant\"}", "null"));
      g4::GenStats st = session.generate(ids, p, [&](const std::string& piece) {
        return r.write(chunk("{\"content\":" + json::quote(piece) + "}", "null"));
      });
      r.write("data: {\"id\":\"" + id + "\",\"object\":\"chat.completion.chunk\",\"model\":\"gemma-4-26b-a4b-it\"," +
              "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + st.finish_reason + "\"}],\"usage\":" +
              usage_json(st) + ",\"timings\":" + timings_json(st) + "}\n\ndata: [DONE]\n\n");
      std::fprintf(stderr, "[stream] %s\n", timings_json(st).c_str());
      return;
    }
    std::string text;
    g4::GenStats st = session.generate(ids, p, [&](const std::string& piece) {
      text += piece;
      return true;
    });
    std::string out = "{\"id\":\"" + id + "\",\"object\":\"chat.completion\",\"model\":\"gemma-4-26b-a4b-it\"," +
                      "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":" + json::quote(text) +
                      "},\"finish_reason\":\"" + st.finish_reason + "\"}],\"usage\":" + usage_json(st) +
                      ",\"timings\":" + timings_json(st) + "}\n";
    r.send(200, "application/json", out);
    std::fprintf(stderr, "[chat] %s free VRAM %.0f MB\n", timings_json(st).c_str(), free_vram_mb());
  });
  std::fprintf(stderr, "listening on http://%s:%d\n", host.c_str(), port);
  server.serve_forever();
}
