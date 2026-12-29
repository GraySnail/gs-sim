#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace gs::tools {

struct NamingCheckResult {
    bool valid = false;
    std::string category;
    std::string model;
    std::string part;
    int lod_level = -1;
    std::string error;
};

// Enforces Category_Model_Part_LODLevel (e.g., Vehicle_SedanA_Body_LOD0).
inline NamingCheckResult ValidateAssetNamingConvention(const std::string& name) {
    NamingCheckResult res;
    if (name.empty()) {
        res.error = "Asset name is empty (expected Category_Model_Part_LODLevel)";
        return res;
    }

    std::vector<std::string> tokens;
    std::stringstream ss(name);
    std::string item;
    while (std::getline(ss, item, '_')) {
        if (!item.empty()) tokens.push_back(item);
    }

    if (tokens.size() < 4) {
        res.error = "Asset name '" + name +
                    "' does not follow Category_Model_Part_LODLevel (need at least 4 underscore-separated parts)";
        return res;
    }

    const std::string& cat = tokens[0];
    static const std::vector<std::string> kAllowedCategories = {
        "Vehicle", "Road", "Building", "Vegetation", "Furniture",
        "Pedestrian", "Prop", "TrafficSign", "TrafficLight", "Decal",
    };
    if (std::find(kAllowedCategories.begin(), kAllowedCategories.end(), cat) == kAllowedCategories.end()) {
        res.error = "Asset name '" + name + "' has unrecognized Category '" + cat + "'";
        return res;
    }

    const std::string& lod_tok = tokens.back();
    if (lod_tok.rfind("LOD", 0) != 0 || lod_tok.size() < 4) {
        res.error = "Asset name '" + name + "' must end with LOD<N> (got '" + lod_tok + "')";
        return res;
    }
    for (size_t i = 3; i < lod_tok.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(lod_tok[i]))) {
            res.error = "Invalid LOD suffix in asset name '" + name + "'";
            return res;
        }
    }

    res.category = cat;
    res.model = tokens[1];
    std::string part_joined = tokens[2];
    for (size_t i = 3; i + 1 < tokens.size(); ++i) {
        part_joined += "_" + tokens[i];
    }
    res.part = part_joined;
    res.lod_level = std::stoi(lod_tok.substr(3));
    res.valid = true;
    return res;
}

// Triangle budgets directly from docs/asset-specification.md across all 5 tables:
// Vehicle, Road, Building, Vegetation, Furniture.
inline std::optional<uint32_t> LookupTriangleBudget(const std::string& category_key,
                                                    uint32_t lod_level) {
    std::string key = category_key;
    std::transform(key.begin(), key.end(), key.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    // {key -> {LOD0, LOD1, LOD2, LOD3, LOD4}}
    static const std::map<std::string, std::vector<uint32_t>> kBudgets = {
        // Vehicle & Traffic Participants
        {"sedan",          {80000, 40000, 15000, 5000, 1500}},
        {"vehicle",        {80000, 40000, 15000, 5000, 1500}},
        {"suv",            {90000, 45000, 18000, 6000, 2000}},
        {"van",            {65000, 30000, 12000, 4000, 1000}},
        {"light_truck",    {80000, 40000, 15000, 5000, 1500}},
        {"bus",            {120000, 60000, 25000, 8000, 3000}},
        {"motorcycle",     {40000, 20000, 8000, 2000, 500}},
        {"bicycle",        {20000, 10000, 4000, 1000, 300}},
        {"pedestrian",     {25000, 10000, 3000, 1000, 500}},
        // Road & Junction
        {"road_straight_100m",      {500, 300, 150}},
        {"road_curve_100m",         {2000, 1000, 500}},
        {"road_complex_curve_100m", {5000, 2500, 1000}},
        {"road_sidewalk_100m",      {800, 400, 200}},
        {"road_curb_100m",          {1000, 500, 250}},
        {"road_guardrail_100m",     {4000, 2000, 800}},
        {"road_junction",           {8000, 4000, 1500}},
        {"road_complex_junction",   {20000, 10000, 4000}},
        {"road_roundabout",         {15000, 7500, 3000}},
        {"road_overpass",           {40000, 20000, 8000}},
        {"road",                    {40000, 20000, 8000}},
        // Building
        {"house",          {15000, 6000, 1500, 200}},
        {"apartment",      {30000, 12000, 3000, 300}},
        {"shop",           {20000, 8000, 2000, 200}},
        {"office",         {40000, 15000, 4000, 500}},
        {"highrise",       {60000, 20000, 5000, 500}},
        {"factory",        {25000, 10000, 2000, 300}},
        {"gas_station",    {30000, 12000, 3000, 500}},
        {"mall",           {80000, 30000, 8000, 1000}},
        {"building",       {60000, 20000, 5000, 500}},
        // Vegetation
        {"large_tree",     {15000, 6000, 1500}},
        {"tree",           {8000, 3000, 800}},
        {"vegetation",     {15000, 6000, 1500}},
        {"bush",           {2000, 800, 200}},
        {"grass",          {100, 40, 12}},
        // Street Furniture & Traffic Facilities
        {"street_lamp",    {1500, 500, 100}},
        {"traffic_light",  {3000, 1000, 200}},
        {"traffic_sign",   {500, 150, 20}},
        {"utility_pole",   {1000, 300, 50}},
        {"traffic_cone",   {500, 150, 30}},
        {"barrier",        {800, 200, 50}},
        {"bus_stop",       {8000, 3000, 500}},
        {"bench",          {2000, 600, 100}},
        {"fire_hydrant",   {2000, 500, 100}},
        {"furniture",      {8000, 3000, 500}},
    };

    auto it = kBudgets.find(key);
    if (it == kBudgets.end() || it->second.empty()) return std::nullopt;
    size_t idx = std::min(static_cast<size_t>(lod_level), it->second.size() - 1);
    return it->second[idx];
}

}  // namespace gs::tools
