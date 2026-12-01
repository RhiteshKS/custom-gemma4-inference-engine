#pragma once
// Minimal blocking HTTP/1.1 server (reusable; POSIX sockets, no dependencies).
// One connection at a time (the engine serves one request at a time anyway). Responses are close-delimited, which
// keeps server-sent-event streaming trivial: write events as they are produced, then close.
#include <functional>
#include <map>
#include <string>

namespace engine::http {

struct Request {
  std::string method, path, query, body;
  std::map<std::string, std::string> headers;  // lower-case keys
};

class Response {
 public:
  explicit Response(int fd) : fd_(fd) {}
  // Whole response at once.
  void send(int status, const std::string& content_type, const std::string& body);
  // Streaming: headers first, then any number of writes. Returns false once the client has gone away.
  bool begin_stream(const std::string& content_type);
  bool write(const std::string& data);
  bool sent() const { return sent_; }

 private:
  bool write_all(const char* p, size_t n);
  int fd_;
  bool sent_ = false, broken_ = false;
};

using Handler = std::function<void(const Request&, Response&)>;

class Server {
 public:
  Server(const std::string& host, int port);
  ~Server();
  void route(const std::string& method, const std::string& path, Handler h);
  void serve_forever();
  int port() const { return port_; }

 private:
  void handle(int fd);
  int listen_fd_ = -1, port_;
  std::map<std::string, Handler> routes_;  // "METHOD path"
};

}  // namespace engine::http
