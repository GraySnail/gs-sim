#pragma once

#include <optional>
#include <string>

#include "tools/map_converter/xodr_model.hpp"

namespace gs::tools {

// Parses an OpenDRIVE (.xodr) file into XodrMap with explicit road/s diagnostics.
std::optional<XodrMap> ParseXodrFile(const std::string& file_path,
                                     std::string* error_out = nullptr);

std::optional<XodrMap> ParseXodrString(const std::string& xml_content,
                                       const std::string& source_label,
                                       std::string* error_out = nullptr);

// Analytic double-precision OpenDRIVE evaluators.
RefPose EvaluateRefPose(const XodrRoad& road, double s);
Vec3d EvaluateRoadPoint(const XodrRoad& road, double s, double t, double h = 0.0);
Vec3d EvaluateSurfaceNormal(const XodrRoad& road, double s, double t);
double EvaluateCubicList(const std::vector<CubicPoly>& polys, double s, double default_val = 0.0);
double EvaluateCubicDeriv(const std::vector<CubicPoly>& polys, double s);
EvaluatedCrossSection EvaluateCrossSection(const XodrRoad& road, double s);
bool IsRoadPointOnBridge(const XodrRoad& road, double s);

}  // namespace gs::tools
