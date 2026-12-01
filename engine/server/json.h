#pragma once
// Minimal JSON value + parser + writer (reusable; no external dependencies).
// Supports everything an OpenAI-style chat request needs: objects, arrays, strings (with \uXXXX and surrogate
// pairs -> UTF-8), numbers (double), true/false/null.
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::json {

struct Value {
  enum class Type { Null, Bool, Number, String, Array, Object } type = Type::Null;
  bool b = false;
  double num = 0;
  std::string str;
  std::vector<Value> arr;
  std::map<std::string, Value> obj;

  bool is_null() const { return type == Type::Null; }
  bool is_string() const { return type == Type::String; }
  bool is_number() const { return type == Type::Number; }
  bool is_array() const { return type == Type::Array; }
  bool is_object() const { return type == Type::Object; }
  bool has(const std::string& k) const { return type == Type::Object && obj.count(k); }
  const Value& operator[](const std::string& k) const;  // Null value if missing
  // typed getters with defaults
  std::string get_string(const std::string& k, const std::string& def = "") const;
  double get_number(const std::string& k, double def) const;
  bool get_bool(const std::string& k, bool def) const;
};

Value parse(const std::string& text);  // throws std::runtime_error on malformed input

// Escapes a string as a JSON string literal (with quotes).
std::string quote(const std::string& s);

}  // namespace engine::json
