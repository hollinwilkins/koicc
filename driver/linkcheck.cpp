// linkcheck.cpp - checks across files when koicc links a program.
//
// Each object compiled by koicc carries a note (TuOutput::Note in
// device/koi_device.h): the device items it defines, the calls between
// device functions, its shaders and the shader pairs it draws. After a link
// succeeds, koicc reads the notes of the objects on the command line and of
// the archive members the linker used (from the linker map file) and
// reports, naming both locations:
//   - device items (structs, functions, constants) defined differently,
//   - recursion across files,
//   - vertex and fragment shaders drawn together whose varyings differ.
// When a link fails on a missing link anchor (__koi_devfn_<name>), it names
// the calls of the missing device function instead.
#include "linkcheck.h"
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <sys/stat.h>

namespace koi {
namespace {

using Line = NoteLine;

std::string readFile(const std::string &Path) {
  std::ifstream F(Path, std::ios::binary);
  if (!F) return "";
  std::stringstream S;
  S << F.rdbuf();
  return S.str();
}

bool isFile(const std::string &P) {
  struct stat St;
  return stat(P.c_str(), &St) == 0 && S_ISREG(St.st_mode);
}

const std::string NoteBegin = "\001KOI-NOTE-1\n", NoteEnd = "\001KOI-END\n";

void notesIn(const std::string &Bytes, const std::string &Obj, std::vector<Line> &Out) {
  const std::string &Begin = NoteBegin, &End = NoteEnd;
  for (size_t P = Bytes.find(Begin); P != std::string::npos; P = Bytes.find(Begin, P + 1)) {
    size_t S = P + Begin.size(), E = Bytes.find(End, S);
    if (E == std::string::npos) break;
    std::istringstream In(Bytes.substr(S, E - S));
    std::string L;
    while (std::getline(In, L)) {
      Line X;
      X.Obj = Obj;
      size_t A = 0;
      for (size_t T; (T = L.find('\t', A)) != std::string::npos; A = T + 1) X.F.push_back(L.substr(A, T - A));
      X.F.push_back(L.substr(A));
      if (!X.F.empty() && !X.F[0].empty()) Out.push_back(X);
    }
  }
}

// The members of an archive (GNU, BSD or thin), with their bytes.
// An archive with no notes in its bytes (Dawn's) is skipped unread; a thin
// archive's members are read.
std::vector<std::pair<std::string, std::string>> members(const std::string &Path) {
  std::vector<std::pair<std::string, std::string>> R;
  std::string A = readFile(Path);
  if (A.compare(0, 8, "!<arch>\n") == 0 && A.find(NoteBegin) == std::string::npos) return R;
  bool Thin = A.compare(0, 8, "!<thin>\n") == 0;
  if (!Thin && A.compare(0, 8, "!<arch>\n") != 0) return R;
  std::string Long, Dir = Path.rfind('/') == std::string::npos ? "" : Path.substr(0, Path.rfind('/') + 1);
  for (size_t P = 8; P + 60 <= A.size();) {
    std::string Name = A.substr(P, 16);
    size_t Size = strtoull(A.substr(P + 48, 10).c_str(), nullptr, 10), D = P + 60;
    while (!Name.empty() && Name.back() == ' ') Name.pop_back();
    bool Special = Name == "/" || Name == "/SYM64/" || Name == "//";
    if (Name == "//") Long = A.substr(D, Size);
    size_t Skip = 0;
    if (Name.size() > 1 && Name[0] == '/' && isdigit((unsigned char)Name[1])) {
      size_t Off = strtoull(Name.c_str() + 1, nullptr, 10), E = Long.find('\n', Off);
      Name = Long.substr(Off, E == std::string::npos ? std::string::npos : E - Off);
    } else if (Name.compare(0, 3, "#1/") == 0) { // BSD: the name follows
      Skip = strtoull(Name.c_str() + 3, nullptr, 10);
      Name = A.substr(D, Skip);
      Name = Name.substr(0, Name.find('\0'));
    }
    if (!Name.empty() && Name.back() == '/') Name.pop_back();
    bool External = Thin && !Special; // thin archives hold paths, not bytes
    if (!Special) {
      if (External) R.push_back({Name, readFile(Name[0] == '/' ? Name : Dir + Name)});
      else R.push_back({Name, A.substr(D + Skip, Size - Skip)});
    }
    if (!External || Special) P = D + Size + (Size & 1);
    else P = D;
  }
  return R;
}

std::string baseName(const std::string &P) {
  size_t I = P.rfind('/');
  return I == std::string::npos ? P : P.substr(I + 1);
}

// "f_name" -> "function 'name'", "S_Name_hash" -> "struct 'Name'".
std::string describe(const std::string &Item) {
  if (Item.compare(0, 2, "f_") == 0) {
    std::string N = Item.substr(2);
    size_t T = N.rfind("_t");
    if (T != std::string::npos && N.size() - T == 10) N = N.substr(0, T); // static: _t<TU hash>
    return "device function '" + N + "'";
  }
  if (Item.compare(0, 2, "S_") == 0) {
    std::string N = Item.substr(2);
    size_t U = N.rfind('_');
    return "struct '" + (U == std::string::npos ? N : N.substr(0, U)) + "'";
  }
  return "device item '" + Item + "'";
}

void diag(const std::string &Loc, const char *Kind, const std::string &Msg) {
  fprintf(stderr, "%s: %s: %s\n", Loc.c_str(), Kind, Msg.c_str());
}

} // namespace

// "path/lib.a(member.o)" in a linker map (GNU and Apple). A plain scan: a
// std::regex over Apple's map, which lists every Dawn member, took 35 s
// with libc++.
std::set<std::pair<std::string, std::string>> usedMembers(const std::string &Map) {
  std::set<std::pair<std::string, std::string>> R;
  std::string M = readFile(Map);
  auto PathChar = [](char C) { return !isspace((unsigned char)C) && C != '(' && C != ')' && C != ':'; };
  for (size_t P = M.find(".a("); P != std::string::npos; P = M.find(".a(", P + 1)) {
    size_t S = P, B = P + 3, E = B;
    while (S > 0 && PathChar(M[S - 1])) --S;
    while (E < M.size() && M[E] != ')' && !isspace((unsigned char)M[E])) ++E;
    if (S == P || E == B || E == M.size() || M[E] != ')') continue;
    R.insert({M.substr(S, P + 2 - S), M.substr(B, E - B)});
  }
  return R;
}

static std::vector<Line> collect(const std::vector<std::string> &Objects,
                                 const std::set<std::pair<std::string, std::string>> &Used, bool AllMembers,
                                 const std::vector<std::string> &Archives) {
  std::vector<Line> L;
  for (auto &O : Objects) notesIn(readFile(O), O, L);
  std::map<std::string, std::set<std::string>> ByArchive;
  for (auto &U : Used) ByArchive[U.first].insert(U.second);
  if (AllMembers)
    for (auto &A : Archives) ByArchive[A];
  for (auto &A : ByArchive) {
    if (!isFile(A.first)) continue;
    for (auto &Mb : members(A.first))
      if (AllMembers || A.second.count(Mb.first) || A.second.count(baseName(Mb.first)))
        notesIn(Mb.second, A.first + "(" + Mb.first + ")", L);
  }
  return L;
}

std::vector<NoteLine> readNotes(const std::vector<std::string> &Inputs) {
  std::vector<NoteLine> L;
  for (auto &I : Inputs) {
    std::string B = readFile(I);
    if (B.compare(0, 8, "!<arch>\n") == 0 || B.compare(0, 8, "!<thin>\n") == 0) {
      for (auto &Mb : members(I)) notesIn(Mb.second, I + "(" + Mb.first + ")", L);
    } else {
      notesIn(B, I, L);
    }
  }
  return L;
}

int checkLink(const std::vector<std::string> &Objects, const std::string &Map) {
  std::vector<Line> L = collect(Objects, usedMembers(Map), false, {});
  int Errors = 0;

  // Items defined differently.
  std::map<std::string, const Line *> Items;
  std::set<std::string> Reported;
  for (auto &X : L) {
    if (X.F[0] != "I" || X.F.size() < 4) continue;
    auto It = Items.emplace(X.F[1], &X);
    const Line *First = It.first->second;
    if (It.second || First->F[2] == X.F[2] || First->Obj == X.Obj || !Reported.insert(X.F[1]).second) continue;
    diag(X.F[3], "error", describe(X.F[1]) + " is defined differently here and in " + First->Obj);
    diag(First->F[3], "note", "the other definition");
    ++Errors;
  }

  // Recursion across files.
  struct Edge {
    std::string To, Loc, Obj;
  };
  std::map<std::string, std::vector<Edge>> G;
  for (auto &X : L)
    if (X.F[0] == "C" && X.F.size() >= 4 && X.F[1].compare(0, 2, "f_") == 0) G[X.F[1]].push_back({X.F[2], X.F[3], X.Obj});
  std::map<std::string, int> State;
  std::vector<std::pair<std::string, const Edge *>> Stack;
  std::set<std::set<std::string>> Cycles;
  std::function<void(const std::string &)> Dfs = [&](const std::string &N) {
    State[N] = 1;
    for (auto &E : G[N]) {
      Stack.push_back({N, &E});
      if (State[E.To] == 1) {
        size_t S = Stack.size();
        while (S > 0 && Stack[S - 1].first != E.To) --S;
        std::set<std::string> Nodes, Objs;
        for (size_t i = S - 1; i < Stack.size(); ++i) Nodes.insert(Stack[i].first), Objs.insert(Stack[i].second->Obj);
        if (S > 0 && Objs.size() > 1 && Cycles.insert(Nodes).second) { // one file's cycles are compile errors
          const Edge *F = Stack[S - 1].second;
          diag(F->Loc, "error", "recursion across files: " + describe(Stack[S - 1].first) + " calls " + describe(F->To) +
                                    ", which leads back to it (WGSL does not allow recursion)");
          for (size_t i = S; i < Stack.size(); ++i)
            diag(Stack[i].second->Loc, "note", describe(Stack[i].first) + " calls " + describe(Stack[i].second->To));
          ++Errors;
        }
      } else if (State[E.To] == 0) {
        Dfs(E.To);
      }
      Stack.pop_back();
    }
    State[N] = 2;
  };
  for (auto &N : G)
    if (State[N.first] == 0) Dfs(N.first);

  // Shaders drawn together.
  std::map<std::pair<std::string, std::string>, const Line *> Shaders; // (stage, name)
  for (auto &X : L)
    if (X.F[0] == "S" && X.F.size() >= 6) Shaders.emplace(std::make_pair(X.F[1], X.F[2]), &X);
  std::set<std::pair<std::string, std::string>> Pairs;
  for (auto &X : L) {
    if (X.F[0] != "W" || X.F.size() < 4 || !Pairs.insert({X.F[1], X.F[2]}).second) continue;
    auto V = Shaders.find({"1", X.F[1]}), F = Shaders.find({"2", X.F[2]});
    if (V == Shaders.end() || F == Shaders.end()) continue;
    const Line &VL = *V->second, &FL = *F->second;
    if (VL.F[3] == FL.F[3] && VL.F[4] == FL.F[4]) continue;
    diag(X.F[3], "error", "vertex shader '" + X.F[1] + "' and fragment shader '" + X.F[2] +
                              "' are drawn together, but their varyings don't match");
    diag(VL.F[5], "note", "'" + X.F[1] + "' outputs " + (VL.F[4].empty() ? "nothing" : VL.F[4]));
    diag(FL.F[5], "note", "'" + X.F[2] + "' takes " + (FL.F[4].empty() ? "nothing" : FL.F[4]));
    ++Errors;
  }
  return Errors;
}

int explainMissing(const std::string &LinkerOutput, const std::vector<std::string> &Objects,
                   const std::vector<std::string> &Archives) {
  static const std::regex Re(R"(__koi_devfn_([A-Za-z_][A-Za-z0-9_]*))");
  std::set<std::string> Missing;
  std::istringstream In(LinkerOutput);
  bool AppleList = false; // Apple's linker: "Undefined symbols ...:", then one quoted name per line
  for (std::string Ln; std::getline(In, Ln);) {
    if (Ln.compare(0, 17, "Undefined symbols") == 0) AppleList = true;
    else if (Ln.compare(0, 3, "ld:") == 0) AppleList = false;
    if (AppleList || Ln.find("undefined") != std::string::npos)
      for (std::sregex_iterator It(Ln.begin(), Ln.end(), Re), E; It != E; ++It) Missing.insert((*It)[1]);
  }
  if (Missing.empty()) return 0;
  std::vector<Line> L = collect(Objects, {}, true, Archives);
  for (auto &N : Missing) {
    bool Found = false;
    std::set<std::string> Seen;
    for (auto &X : L)
      if (X.F[0] == "C" && X.F.size() >= 5 && X.F[2] == "f_" + N && Seen.insert(X.F[3]).second) {
        diag(X.F[3], "error", "device function '" + N + "' is called here, but no object in the link defines it");
        diag(X.F[4], "note", "'" + N + "' is declared here");
        Found = true;
      }
    if (!Found) fprintf(stderr, "koicc: error: device function '%s' is called, but no object in the link defines it\n",
                        N.c_str());
  }
  return (int)Missing.size();
}

} // namespace koi
