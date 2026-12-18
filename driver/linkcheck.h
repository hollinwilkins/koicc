// linkcheck.h - checks across files at link time (see linkcheck.cpp).
#pragma once
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace koi {
// One line of an object's note: tab-separated fields (F[0] is the kind) and
// the object or archive member it came from.
struct NoteLine {
  std::vector<std::string> F;
  std::string Obj;
};
// The notes of Inputs: objects, every member of archives, and note files
// (koicc --koi-emit's), in order.
std::vector<NoteLine> readNotes(const std::vector<std::string> &Inputs);

// (archive, member) pairs the linker map file names.
std::set<std::pair<std::string, std::string>> usedMembers(const std::string &Map);
// After a successful link: checks the notes of the objects and of the
// archive members the map file lists. Prints errors; returns their number.
int checkLink(const std::vector<std::string> &Objects, const std::string &Map);
// After a failed link: if the linker output names missing link anchors,
// prints where those device functions are called (searching the objects and
// every member of the archives). Returns the number of missing functions.
int explainMissing(const std::string &LinkerOutput, const std::vector<std::string> &Objects,
                   const std::vector<std::string> &Archives);
} // namespace koi
