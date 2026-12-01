#include "engine/server/http.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace engine::http {

static const char* reason(int status) {
  switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 413: return "Payload Too Large";
    case 500: return "Internal Server Error";
    default: return "Status";
  }
}

bool Response::write_all(const char* p, size_t n) {
  if (broken_) return false;
  while (n > 0) {
    ssize_t w = ::send(fd_, p, n, MSG_NOSIGNAL);
    if (w <= 0) {
      broken_ = true;
      return false;
    }
    p += w;
    n -= static_cast<size_t>(w);
  }
  return true;
}

void Response::send(int status, const std::string& content_type, const std::string& body) {
  std::string h = "HTTP/1.1 " + std::to_string(status) + " " + reason(status) + "\r\nContent-Type: " + content_type +
                  "\r\nContent-Length: " + std::to_string(body.size()) +
                  "\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
  write_all(h.data(), h.size());
  write_all(body.data(), body.size());
  sent_ = true;
}

bool Response::begin_stream(const std::string& content_type) {
  std::string h = "HTTP/1.1 200 OK\r\nContent-Type: " + content_type +
                  "\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
  sent_ = true;
  return write_all(h.data(), h.size());
}

bool Response::write(const std::string& data) { return write_all(data.data(), data.size()); }

Server::Server(const std::string& host, int port) : port_(port) {
  ::signal(SIGPIPE, SIG_IGN);
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) throw std::runtime_error("socket() failed");
  int one = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) throw std::runtime_error("bad host " + host);
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0)
    throw std::runtime_error("bind failed on " + host + ":" + std::to_string(port) + ": " + std::strerror(errno));
  if (::listen(listen_fd_, 16) != 0) throw std::runtime_error("listen failed");
}

Server::~Server() {
  if (listen_fd_ >= 0) ::close(listen_fd_);
}

void Server::route(const std::string& method, const std::string& path, Handler h) {
  routes_[method + " " + path] = std::move(h);
}

void Server::serve_forever() {
  for (;;) {
    int fd = ::accept(listen_fd_, nullptr, nullptr);
    if (fd < 0) continue;
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));  // stream tokens without Nagle delay
    try {
      handle(fd);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "request failed: %s\n", e.what());
    }
    ::close(fd);
  }
}

void Server::handle(int fd) {
  constexpr size_t kMaxRequest = 16u << 20;
  std::string buf;
  char tmp[65536];
  size_t header_end = std::string::npos;
  while (header_end == std::string::npos) {
    ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
    if (r <= 0) return;
    buf.append(tmp, static_cast<size_t>(r));
    header_end = buf.find("\r\n\r\n");
    if (buf.size() > kMaxRequest) return;
  }
  Request req;
  {
    size_t line_end = buf.find("\r\n");
    std::string line = buf.substr(0, line_end);
    size_t a = line.find(' '), b = line.find(' ', a + 1);
    if (a == std::string::npos || b == std::string::npos) return;
    req.method = line.substr(0, a);
    std::string target = line.substr(a + 1, b - a - 1);
    size_t q = target.find('?');
    req.path = target.substr(0, q);
    if (q != std::string::npos) req.query = target.substr(q + 1);
    size_t pos = line_end + 2;
    while (pos < header_end) {
      size_t e = buf.find("\r\n", pos);
      std::string h = buf.substr(pos, e - pos);
      size_t c = h.find(':');
      if (c != std::string::npos) {
        std::string k = h.substr(0, c), v = h.substr(c + 1);
        std::transform(k.begin(), k.end(), k.begin(), [](unsigned char ch) { return std::tolower(ch); });
        v.erase(0, v.find_first_not_of(" \t"));
        req.headers[k] = v;
      }
      pos = e + 2;
    }
  }
  size_t content_length = 0;
  if (auto it = req.headers.find("content-length"); it != req.headers.end()) content_length = std::stoul(it->second);
  Response res(fd);
  if (content_length > kMaxRequest) {
    res.send(413, "text/plain", "request too large\n");
    return;
  }
  req.body = buf.substr(header_end + 4);
  while (req.body.size() < content_length) {
    ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
    if (r <= 0) return;
    req.body.append(tmp, static_cast<size_t>(r));
  }
  if (req.method == "OPTIONS") {  // CORS preflight for browser clients
    std::string h = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, "
                    "POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: "
                    "close\r\n\r\n";
    ::send(fd, h.data(), h.size(), MSG_NOSIGNAL);
    return;
  }
  auto it = routes_.find(req.method + " " + req.path);
  if (it == routes_.end()) {
    res.send(404, "application/json", "{\"error\":\"not found\"}\n");
    return;
  }
  try {
    it->second(req, res);
  } catch (const std::exception& e) {
    std::string msg = e.what();
    for (char& c : msg)
      if (c == '"' || c == '\\' || static_cast<unsigned char>(c) < 0x20) c = ' ';
    if (!res.sent()) res.send(400, "application/json", "{\"error\":\"" + msg + "\"}\n");
  }
}

}  // namespace engine::http
