#include "tools/map_converter/standard_maps.hpp"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "tools/map_converter/road_builder.hpp"
#include "tools/map_converter/xodr_parser.hpp"

namespace gs::tools {

namespace fs = std::filesystem;

namespace {

std::string Fmt(double v) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(9) << v;
    return oss.str();
}

// Helper to advance (x, y, hdg) along a spiral segment using 8-pt Gauss-Legendre.
void AdvanceSpiral(double& x, double& y, double& hdg, double len, double c0, double c1) {
    static constexpr std::array<double, 8> kNodes = {
        -0.96028985649753623, -0.79666647741362674, -0.52553240991632899, -0.18343464249564980,
         0.18343464249564980,  0.52553240991632899,  0.79666647741362674,  0.96028985649753623,
    };
    static constexpr std::array<double, 8> kWeights = {
         0.10122853629037626,  0.22238103445337447,  0.31370664587788729,  0.36268378337836198,
         0.36268378337836198,  0.31370664587788729,  0.22238103445337447,  0.10122853629037626,
    };
    double k_dot = (len > 1e-12) ? (c1 - c0) / len : 0.0;
    int subs = std::max(1, static_cast<int>(std::ceil(len / 5.0)));
    double h = len / static_cast<double>(subs);
    double dx = 0.0, dy = 0.0;
    for (int seg = 0; seg < subs; ++seg) {
        double a = seg * h;
        double mid = a + 0.5 * h;
        double half = 0.5 * h;
        for (size_t i = 0; i < kNodes.size(); ++i) {
            double u = mid + half * kNodes[i];
            double th = hdg + c0 * u + 0.5 * k_dot * u * u;
            double w = half * kWeights[i];
            dx += w * std::cos(th);
            dy += w * std::sin(th);
        }
    }
    x += dx;
    y += dy;
    hdg += c0 * len + 0.5 * k_dot * len * len;
}

void AdvanceArc(double& x, double& y, double& hdg, double len, double k) {
    double th = hdg + k * len;
    x += (std::sin(th) - std::sin(hdg)) / k;
    y += (std::cos(hdg) - std::cos(th)) / k;
    hdg = th;
}

void AdvanceLine(double& x, double& y, double hdg, double len) {
    x += len * std::cos(hdg);
    y += len * std::sin(hdg);
}

// Map01: 600 m 4-lane straight road crossing 256 m and 512 m ENU tile seams.
std::string BuildMap01Xodr() {
    return R"(<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="6" name="Map01" version="1.00" date="2026-01-01"/>
  <road name="Straight_600m_4Lane" length="600.0" id="1" junction="-1">
    <planView>
      <geometry s="0.0" x="0.0" y="10.0" hdg="0.0" length="600.0">
        <line/>
      </geometry>
    </planView>
    <elevationProfile>
      <elevation s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/>
    </elevationProfile>
    <lateralProfile>
      <superelevation s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/>
    </lateralProfile>
    <lanes>
      <laneOffset s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/>
      <laneSection s="0.0">
        <left>
          <lane id="3" type="sidewalk" level="false">
            <width sOffset="0.0" a="1.8" b="0.0" c="0.0" d="0.0"/>
            <height sOffset="0.0" inner="0.15" outer="0.15"/>
          </lane>
          <lane id="2" type="driving" level="false">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark sOffset="0.0" type="solid" color="white" width="0.15"/>
          </lane>
          <lane id="1" type="driving" level="false">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark sOffset="0.0" type="broken" color="white" width="0.12"/>
          </lane>
        </left>
        <center>
          <lane id="0" type="none" level="false">
            <roadMark sOffset="0.0" type="solid" color="yellow" width="0.15"/>
          </lane>
        </center>
        <right>
          <lane id="-1" type="driving" level="false">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark sOffset="0.0" type="broken" color="white" width="0.12"/>
          </lane>
          <lane id="-2" type="driving" level="false">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark sOffset="0.0" type="solid" color="white" width="0.15"/>
          </lane>
          <lane id="-3" type="sidewalk" level="false">
            <width sOffset="0.0" a="1.8" b="0.0" c="0.0" d="0.0"/>
            <height sOffset="0.0" inner="0.15" outer="0.15"/>
          </lane>
        </right>
      </laneSection>
    </lanes>
    <objects>
      <object id="lamp_1" name="StreetLamp_01" type="pole" s="60.0" t="8.2" zOffset="0.15" hdg="0.0" length="0.3" width="0.3" height="6.0"/>
      <object id="lamp_2" name="StreetLamp_02" type="pole" s="260.0" t="8.2" zOffset="0.15" hdg="0.0" length="0.3" width="0.3" height="6.0"/>
      <object id="lamp_3" name="StreetLamp_03" type="pole" s="520.0" t="8.2" zOffset="0.15" hdg="0.0" length="0.3" width="0.3" height="6.0"/>
    </objects>
  </road>
</OpenDRIVE>
)";
}

// Map02: S-curves & clothoids (line -> spiral -> arc -> spiral -> spiral -> arc -> spiral -> line).
std::string BuildMap02Xodr() {
    double x = 0.0, y = 20.0, hdg = 0.0, s = 0.0;
    std::ostringstream pv;

    auto add_line = [&](double len) {
        pv << "      <geometry s=\"" << Fmt(s) << "\" x=\"" << Fmt(x) << "\" y=\"" << Fmt(y)
           << "\" hdg=\"" << Fmt(hdg) << "\" length=\"" << Fmt(len) << "\"><line/></geometry>\n";
        AdvanceLine(x, y, hdg, len);
        s += len;
    };
    auto add_spiral = [&](double len, double c0, double c1) {
        pv << "      <geometry s=\"" << Fmt(s) << "\" x=\"" << Fmt(x) << "\" y=\"" << Fmt(y)
           << "\" hdg=\"" << Fmt(hdg) << "\" length=\"" << Fmt(len) << "\"><spiral curvStart=\""
           << Fmt(c0) << "\" curvEnd=\"" << Fmt(c1) << "\"/></geometry>\n";
        AdvanceSpiral(x, y, hdg, len, c0, c1);
        s += len;
    };
    auto add_arc = [&](double len, double k) {
        pv << "      <geometry s=\"" << Fmt(s) << "\" x=\"" << Fmt(x) << "\" y=\"" << Fmt(y)
           << "\" hdg=\"" << Fmt(hdg) << "\" length=\"" << Fmt(len) << "\"><arc curvature=\""
           << Fmt(k) << "\"/></geometry>\n";
        AdvanceArc(x, y, hdg, len, k);
        s += len;
    };

    const double kMaxCurv = 0.012;  // R ~ 83.3 m
    add_line(40.0);
    add_spiral(40.0, 0.0, kMaxCurv);
    add_arc(60.0, kMaxCurv);
    add_spiral(40.0, kMaxCurv, 0.0);
    add_spiral(40.0, 0.0, -kMaxCurv);
    add_arc(60.0, -kMaxCurv);
    add_spiral(40.0, -kMaxCurv, 0.0);
    add_line(40.0);

    std::ostringstream xml;
    xml << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<OpenDRIVE>\n"
        << "  <header revMajor=\"1\" revMinor=\"6\" name=\"Map02\" version=\"1.00\" date=\"2026-01-01\"/>\n"
        << "  <road name=\"SCurve_Clothoid\" length=\"" << Fmt(s) << "\" id=\"1\" junction=\"-1\">\n"
        << "    <planView>\n" << pv.str() << "    </planView>\n"
        << "    <elevationProfile><elevation s=\"0.0\" a=\"0.0\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/></elevationProfile>\n"
        << "    <lateralProfile><superelevation s=\"0.0\" a=\"0.0\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/></lateralProfile>\n"
        << "    <lanes>\n"
        << "      <laneSection s=\"0.0\">\n"
        << "        <left>\n"
        << "          <lane id=\"1\" type=\"driving\" level=\"false\">\n"
        << "            <width sOffset=\"0.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "            <roadMark sOffset=\"0.0\" type=\"solid\" color=\"white\" width=\"0.12\"/>\n"
        << "          </lane>\n"
        << "        </left>\n"
        << "        <center>\n"
        << "          <lane id=\"0\" type=\"none\" level=\"false\">\n"
        << "            <roadMark sOffset=\"0.0\" type=\"solid\" color=\"yellow\" width=\"0.12\"/>\n"
        << "          </lane>\n"
        << "        </center>\n"
        << "        <right>\n"
        << "          <lane id=\"-1\" type=\"driving\" level=\"false\">\n"
        << "            <width sOffset=\"0.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "            <roadMark sOffset=\"0.0\" type=\"solid\" color=\"white\" width=\"0.12\"/>\n"
        << "          </lane>\n"
        << "        </right>\n"
        << "      </laneSection>\n"
        << "    </lanes>\n"
        << "  </road>\n"
        << "</OpenDRIVE>\n";
    return xml.str();
}

// Map03: Grade (crest & sag cubic elevation) & banked curve with superelevation.
std::string BuildMap03Xodr() {
    double x = 0.0, y = 20.0, hdg = 0.0, s = 0.0;
    std::ostringstream pv;

    pv << "      <geometry s=\"0.0\" x=\"0.0\" y=\"20.0\" hdg=\"0.0\" length=\"100.0\"><line/></geometry>\n";
    AdvanceLine(x, y, hdg, 100.0);
    s += 100.0;

    pv << "      <geometry s=\"" << Fmt(s) << "\" x=\"" << Fmt(x) << "\" y=\"" << Fmt(y)
       << "\" hdg=\"" << Fmt(hdg) << "\" length=\"120.0\"><arc curvature=\"0.008\"/></geometry>\n";
    AdvanceArc(x, y, hdg, 120.0, 0.008);
    s += 120.0;

    pv << "      <geometry s=\"" << Fmt(s) << "\" x=\"" << Fmt(x) << "\" y=\"" << Fmt(y)
       << "\" hdg=\"" << Fmt(hdg) << "\" length=\"100.0\"><line/></geometry>\n";
    s += 100.0;

    // Smooth C1 elevation: 0..160 rises from 0 to 4.8m via cubic Hermite (3*(u^2) - 2*(u^3))*4.8
    // 160..320 descends from 4.8m back to 0.8m via cubic Hermite
    double c_up = 3.0 * 4.8 / (160.0 * 160.0);
    double d_up = -2.0 * 4.8 / (160.0 * 160.0 * 160.0);
    double c_dn = 3.0 * (-4.0) / (160.0 * 160.0);
    double d_dn = -2.0 * (-4.0) / (160.0 * 160.0 * 160.0);

    // Smooth superelevation over banked arc (s in [100, 220]): ramps up to 0.06 rad (~3.4 deg) and back
    double se_c = 3.0 * 0.06 / (60.0 * 60.0);
    double se_d = -2.0 * 0.06 / (60.0 * 60.0 * 60.0);

    std::ostringstream xml;
    xml << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<OpenDRIVE>\n"
        << "  <header revMajor=\"1\" revMinor=\"6\" name=\"Map03\" version=\"1.00\" date=\"2026-01-01\"/>\n"
        << "  <road name=\"Grade_And_Superelevation\" length=\"" << Fmt(s) << "\" id=\"1\" junction=\"-1\">\n"
        << "    <planView>\n" << pv.str() << "    </planView>\n"
        << "    <elevationProfile>\n"
        << "      <elevation s=\"0.0\" a=\"0.0\" b=\"0.0\" c=\"" << Fmt(c_up) << "\" d=\"" << Fmt(d_up) << "\"/>\n"
        << "      <elevation s=\"160.0\" a=\"4.8\" b=\"0.0\" c=\"" << Fmt(c_dn) << "\" d=\"" << Fmt(d_dn) << "\"/>\n"
        << "    </elevationProfile>\n"
        << "    <lateralProfile>\n"
        << "      <superelevation s=\"0.0\" a=\"0.0\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "      <superelevation s=\"100.0\" a=\"0.0\" b=\"0.0\" c=\"" << Fmt(se_c) << "\" d=\"" << Fmt(se_d) << "\"/>\n"
        << "      <superelevation s=\"160.0\" a=\"0.06\" b=\"0.0\" c=\"" << Fmt(-se_c) << "\" d=\"" << Fmt(-se_d) << "\"/>\n"
        << "      <superelevation s=\"220.0\" a=\"0.0\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "    </lateralProfile>\n"
        << "    <lanes>\n"
        << "      <laneSection s=\"0.0\">\n"
        << "        <left>\n"
        << "          <lane id=\"2\" type=\"sidewalk\" level=\"false\">\n"
        << "            <width sOffset=\"0.0\" a=\"1.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "            <height sOffset=\"0.0\" inner=\"0.15\" outer=\"0.15\"/>\n"
        << "          </lane>\n"
        << "          <lane id=\"1\" type=\"driving\" level=\"false\">\n"
        << "            <width sOffset=\"0.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "            <roadMark sOffset=\"0.0\" type=\"solid\" color=\"white\" width=\"0.12\"/>\n"
        << "          </lane>\n"
        << "        </left>\n"
        << "        <center>\n"
        << "          <lane id=\"0\" type=\"none\" level=\"false\">\n"
        << "            <roadMark sOffset=\"0.0\" type=\"solid\" color=\"yellow\" width=\"0.12\"/>\n"
        << "          </lane>\n"
        << "        </center>\n"
        << "        <right>\n"
        << "          <lane id=\"-1\" type=\"driving\" level=\"false\">\n"
        << "            <width sOffset=\"0.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "            <roadMark sOffset=\"0.0\" type=\"solid\" color=\"white\" width=\"0.12\"/>\n"
        << "          </lane>\n"
        << "          <lane id=\"-2\" type=\"sidewalk\" level=\"false\">\n"
        << "            <width sOffset=\"0.0\" a=\"1.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "            <height sOffset=\"0.0\" inner=\"0.15\" outer=\"0.15\"/>\n"
        << "          </lane>\n"
        << "        </right>\n"
        << "      </laneSection>\n"
        << "    </lanes>\n"
        << "  </road>\n"
        << "</OpenDRIVE>\n";
    return xml.str();
}

// Map04: Lane widening (0 -> 3.5m), full-width auxiliary lane, and pinch-to-zero taper (3.5 -> 0m).
std::string BuildMap04Xodr() {
    double c_w = 3.0 * 3.5 / (60.0 * 60.0);
    double d_w = -2.0 * 3.5 / (60.0 * 60.0 * 60.0);
    std::ostringstream xml;
    xml << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<OpenDRIVE>\n"
        << "  <header revMajor=\"1\" revMinor=\"6\" name=\"Map04\" version=\"1.00\" date=\"2026-01-01\"/>\n"
        << "  <road name=\"Lane_Widening_And_Pinch\" length=\"300.0\" id=\"1\" junction=\"-1\">\n"
        << "    <planView>\n"
        << "      <geometry s=\"0.0\" x=\"0.0\" y=\"20.0\" hdg=\"0.0\" length=\"300.0\"><line/></geometry>\n"
        << "    </planView>\n"
        << "    <elevationProfile><elevation s=\"0.0\" a=\"0.0\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/></elevationProfile>\n"
        << "    <lanes>\n"
        << "      <laneSection s=\"0.0\">\n"
        << "        <left>\n"
        << "          <lane id=\"1\" type=\"driving\" level=\"false\">\n"
        << "            <width sOffset=\"0.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "            <roadMark sOffset=\"0.0\" type=\"solid\" color=\"white\" width=\"0.12\"/>\n"
        << "          </lane>\n"
        << "        </left>\n"
        << "        <center><lane id=\"0\" type=\"none\" level=\"false\"><roadMark sOffset=\"0.0\" type=\"solid\" color=\"yellow\" width=\"0.12\"/></lane></center>\n"
        << "        <right>\n"
        << "          <lane id=\"-1\" type=\"driving\" level=\"false\">\n"
        << "            <width sOffset=\"0.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "            <roadMark sOffset=\"0.0\" type=\"solid\" color=\"white\" width=\"0.12\"/>\n"
        << "          </lane>\n"
        << "        </right>\n"
        << "      </laneSection>\n"
        << "      <laneSection s=\"60.0\">\n"
        << "        <left>\n"
        << "          <lane id=\"1\" type=\"driving\" level=\"false\">\n"
        << "            <width sOffset=\"0.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "            <roadMark sOffset=\"0.0\" type=\"solid\" color=\"white\" width=\"0.12\"/>\n"
        << "          </lane>\n"
        << "        </left>\n"
        << "        <center><lane id=\"0\" type=\"none\" level=\"false\"><roadMark sOffset=\"0.0\" type=\"solid\" color=\"yellow\" width=\"0.12\"/></lane></center>\n"
        << "        <right>\n"
        << "          <lane id=\"-1\" type=\"driving\" level=\"false\">\n"
        << "            <width sOffset=\"0.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "            <roadMark sOffset=\"0.0\" type=\"broken\" color=\"white\" width=\"0.12\"/>\n"
        << "          </lane>\n"
        << "          <lane id=\"-2\" type=\"driving\" level=\"false\">\n"
        << "            <width sOffset=\"0.0\" a=\"0.0\" b=\"0.0\" c=\"" << Fmt(c_w) << "\" d=\"" << Fmt(d_w) << "\"/>\n"
        << "            <width sOffset=\"60.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "            <width sOffset=\"120.0\" a=\"3.5\" b=\"0.0\" c=\"" << Fmt(-c_w) << "\" d=\"" << Fmt(-d_w) << "\"/>\n"
        << "            <roadMark sOffset=\"0.0\" type=\"solid\" color=\"white\" width=\"0.12\"/>\n"
        << "          </lane>\n"
        << "        </right>\n"
        << "      </laneSection>\n"
        << "      <laneSection s=\"240.0\">\n"
        << "        <left>\n"
        << "          <lane id=\"1\" type=\"driving\" level=\"false\">\n"
        << "            <width sOffset=\"0.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "            <roadMark sOffset=\"0.0\" type=\"solid\" color=\"white\" width=\"0.12\"/>\n"
        << "          </lane>\n"
        << "        </left>\n"
        << "        <center><lane id=\"0\" type=\"none\" level=\"false\"><roadMark sOffset=\"0.0\" type=\"solid\" color=\"yellow\" width=\"0.12\"/></lane></center>\n"
        << "        <right>\n"
        << "          <lane id=\"-1\" type=\"driving\" level=\"false\">\n"
        << "            <width sOffset=\"0.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "            <roadMark sOffset=\"0.0\" type=\"solid\" color=\"white\" width=\"0.12\"/>\n"
        << "          </lane>\n"
        << "        </right>\n"
        << "      </laneSection>\n"
        << "    </lanes>\n"
        << "  </road>\n"
        << "</OpenDRIVE>\n";
    return xml.str();
}

// Map05: 4-way signalized junction at (100, 100) with stop lines, signals, and connecting roads.
std::string BuildMap05Xodr() {
    auto two_lane_block = []() {
        return R"(
    <elevationProfile><elevation s="0.0" a="0.0" b="0.0" c="0.0" d="0.0"/></elevationProfile>
    <lanes>
      <laneSection s="0.0">
        <left>
          <lane id="1" type="driving" level="false">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark sOffset="0.0" type="solid" color="white" width="0.12"/>
          </lane>
        </left>
        <center>
          <lane id="0" type="none" level="false">
            <roadMark sOffset="0.0" type="solid" color="yellow" width="0.12"/>
          </lane>
        </center>
        <right>
          <lane id="-1" type="driving" level="false">
            <width sOffset="0.0" a="3.5" b="0.0" c="0.0" d="0.0"/>
            <roadMark sOffset="0.0" type="solid" color="white" width="0.12"/>
          </lane>
        </right>
      </laneSection>
    </lanes>)";
    };

    std::ostringstream xml;
    xml << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<OpenDRIVE>\n"
        << "  <header revMajor=\"1\" revMinor=\"6\" name=\"Map05\" version=\"1.00\" date=\"2026-01-01\"/>\n"
        // West approach: x=0..90, y=100, hdg=0 -> junction 100
        << "  <road name=\"Approach_West\" length=\"90.0\" id=\"1\" junction=\"-1\">\n"
        << "    <link><successor elementType=\"junction\" elementId=\"100\"/></link>\n"
        << "    <planView><geometry s=\"0.0\" x=\"0.0\" y=\"100.0\" hdg=\"0.0\" length=\"90.0\"><line/></geometry></planView>"
        << two_lane_block() << "\n"
        << "    <objects><object id=\"stop_w\" name=\"StopLine_West\" type=\"stopLine\" s=\"88.0\" t=\"-1.75\" zOffset=\"0.0\" hdg=\"0.0\" length=\"0.4\" width=\"3.5\" height=\"0.01\"/></objects>\n"
        << "    <signals><signal id=\"tl_w\" name=\"TrafficLight_West\" s=\"89.0\" t=\"-4.2\" dynamic=\"yes\" orientation=\"+\" zOffset=\"4.5\" type=\"1000001\" subtype=\"-1\"/></signals>\n"
        << "  </road>\n"
        // East approach: x=110..200, y=100, hdg=0 -> predecessor junction 100
        << "  <road name=\"Approach_East\" length=\"90.0\" id=\"2\" junction=\"-1\">\n"
        << "    <link><predecessor elementType=\"junction\" elementId=\"100\"/></link>\n"
        << "    <planView><geometry s=\"0.0\" x=\"110.0\" y=\"100.0\" hdg=\"0.0\" length=\"90.0\"><line/></geometry></planView>"
        << two_lane_block() << "\n"
        << "    <objects><object id=\"stop_e\" name=\"StopLine_East\" type=\"stopLine\" s=\"2.0\" t=\"1.75\" zOffset=\"0.0\" hdg=\"0.0\" length=\"0.4\" width=\"3.5\" height=\"0.01\"/></objects>\n"
        << "    <signals><signal id=\"tl_e\" name=\"TrafficLight_East\" s=\"1.0\" t=\"4.2\" dynamic=\"yes\" orientation=\"-\" zOffset=\"4.5\" type=\"1000001\" subtype=\"-1\"/></signals>\n"
        << "  </road>\n"
        // South approach: x=100, y=0..90, hdg=pi/2 -> successor junction 100
        << "  <road name=\"Approach_South\" length=\"90.0\" id=\"3\" junction=\"-1\">\n"
        << "    <link><successor elementType=\"junction\" elementId=\"100\"/></link>\n"
        << "    <planView><geometry s=\"0.0\" x=\"100.0\" y=\"0.0\" hdg=\"" << Fmt(kPiD * 0.5) << "\" length=\"90.0\"><line/></geometry></planView>"
        << two_lane_block() << "\n"
        << "    <objects><object id=\"stop_s\" name=\"StopLine_South\" type=\"stopLine\" s=\"88.0\" t=\"-1.75\" zOffset=\"0.0\" hdg=\"0.0\" length=\"0.4\" width=\"3.5\" height=\"0.01\"/></objects>\n"
        << "    <signals><signal id=\"tl_s\" name=\"TrafficLight_South\" s=\"89.0\" t=\"-4.2\" dynamic=\"yes\" orientation=\"+\" zOffset=\"4.5\" type=\"1000001\" subtype=\"-1\"/></signals>\n"
        << "  </road>\n"
        // North approach: x=100, y=110..200, hdg=pi/2 -> predecessor junction 100
        << "  <road name=\"Approach_North\" length=\"90.0\" id=\"4\" junction=\"-1\">\n"
        << "    <link><predecessor elementType=\"junction\" elementId=\"100\"/></link>\n"
        << "    <planView><geometry s=\"0.0\" x=\"100.0\" y=\"110.0\" hdg=\"" << Fmt(kPiD * 0.5) << "\" length=\"90.0\"><line/></geometry></planView>"
        << two_lane_block() << "\n"
        << "    <objects><object id=\"stop_n\" name=\"StopLine_North\" type=\"stopLine\" s=\"2.0\" t=\"1.75\" zOffset=\"0.0\" hdg=\"0.0\" length=\"0.4\" width=\"3.5\" height=\"0.01\"/></objects>\n"
        << "    <signals><signal id=\"tl_n\" name=\"TrafficLight_North\" s=\"1.0\" t=\"4.2\" dynamic=\"yes\" orientation=\"-\" zOffset=\"4.5\" type=\"1000001\" subtype=\"-1\"/></signals>\n"
        << "  </road>\n"
        // Connecting road EW straight: x=90..110, y=100
        << "  <road name=\"Conn_EW\" length=\"20.0\" id=\"10\" junction=\"100\">\n"
        << "    <link><predecessor elementType=\"road\" elementId=\"1\" contactPoint=\"end\"/><successor elementType=\"road\" elementId=\"2\" contactPoint=\"start\"/></link>\n"
        << "    <planView><geometry s=\"0.0\" x=\"90.0\" y=\"100.0\" hdg=\"0.0\" length=\"20.0\"><line/></geometry></planView>"
        << two_lane_block() << "\n"
        << "  </road>\n"
        // Connecting road SN straight: x=100, y=90..110
        << "  <road name=\"Conn_SN\" length=\"20.0\" id=\"11\" junction=\"100\">\n"
        << "    <link><predecessor elementType=\"road\" elementId=\"3\" contactPoint=\"end\"/><successor elementType=\"road\" elementId=\"4\" contactPoint=\"start\"/></link>\n"
        << "    <planView><geometry s=\"0.0\" x=\"100.0\" y=\"90.0\" hdg=\"" << Fmt(kPiD * 0.5) << "\" length=\"20.0\"><line/></geometry></planView>"
        << two_lane_block() << "\n"
        << "  </road>\n"
        << "  <junction id=\"100\" name=\"FourWay_Intersection\">\n"
        << "    <connection id=\"0\" incomingRoad=\"1\" connectingRoad=\"10\" contactPoint=\"start\"><laneLink from=\"-1\" to=\"-1\"/></connection>\n"
        << "    <connection id=\"1\" incomingRoad=\"2\" connectingRoad=\"10\" contactPoint=\"end\"><laneLink from=\"1\" to=\"1\"/></connection>\n"
        << "    <connection id=\"2\" incomingRoad=\"3\" connectingRoad=\"11\" contactPoint=\"start\"><laneLink from=\"-1\" to=\"-1\"/></connection>\n"
        << "    <connection id=\"3\" incomingRoad=\"4\" connectingRoad=\"11\" contactPoint=\"end\"><laneLink from=\"1\" to=\"1\"/></connection>\n"
        << "  </junction>\n"
        << "</OpenDRIVE>\n";
    return xml.str();
}

// Map06: Vertically overlapping overpass/underpass (ground road z=0 along +X, overpass z=6.0m bridge along +Y).
std::string BuildMap06Xodr() {
    // Overpass rises from z=0 to z=6.0m over s in [0, 120], flat bridge span s in [120, 180] at z=6.0m,
    // descends back to z=0 over s in [180, 300]. Crosses over ground road at (x=150, y=150)!
    double c_up = 3.0 * 6.0 / (120.0 * 120.0);
    double d_up = -2.0 * 6.0 / (120.0 * 120.0 * 120.0);
    double c_dn = 3.0 * (-6.0) / (120.0 * 120.0);
    double d_dn = -2.0 * (-6.0) / (120.0 * 120.0 * 120.0);

    std::ostringstream xml;
    xml << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<OpenDRIVE>\n"
        << "  <header revMajor=\"1\" revMinor=\"6\" name=\"Map06\" version=\"1.00\" date=\"2026-01-01\"/>\n"
        << "  <road name=\"Underpass_Ground\" length=\"300.0\" id=\"1\" junction=\"-1\">\n"
        << "    <planView><geometry s=\"0.0\" x=\"0.0\" y=\"150.0\" hdg=\"0.0\" length=\"300.0\"><line/></geometry></planView>\n"
        << "    <elevationProfile><elevation s=\"0.0\" a=\"0.0\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/></elevationProfile>\n"
        << "    <lanes>\n"
        << "      <laneSection s=\"0.0\">\n"
        << "        <left><lane id=\"1\" type=\"driving\" level=\"false\"><width sOffset=\"0.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/><roadMark sOffset=\"0.0\" type=\"solid\" color=\"white\" width=\"0.12\"/></lane></left>\n"
        << "        <center><lane id=\"0\" type=\"none\" level=\"false\"><roadMark sOffset=\"0.0\" type=\"solid\" color=\"yellow\" width=\"0.12\"/></lane></center>\n"
        << "        <right><lane id=\"-1\" type=\"driving\" level=\"false\"><width sOffset=\"0.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/><roadMark sOffset=\"0.0\" type=\"solid\" color=\"white\" width=\"0.12\"/></lane></right>\n"
        << "      </laneSection>\n"
        << "    </lanes>\n"
        << "  </road>\n"
        << "  <road name=\"Overpass_Bridge\" length=\"300.0\" id=\"2\" junction=\"-1\">\n"
        << "    <planView><geometry s=\"0.0\" x=\"150.0\" y=\"0.0\" hdg=\"" << Fmt(kPiD * 0.5) << "\" length=\"300.0\"><line/></geometry></planView>\n"
        << "    <elevationProfile>\n"
        << "      <elevation s=\"0.0\" a=\"0.0\" b=\"0.0\" c=\"" << Fmt(c_up) << "\" d=\"" << Fmt(d_up) << "\"/>\n"
        << "      <elevation s=\"120.0\" a=\"6.0\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/>\n"
        << "      <elevation s=\"180.0\" a=\"6.0\" b=\"0.0\" c=\"" << Fmt(c_dn) << "\" d=\"" << Fmt(d_dn) << "\"/>\n"
        << "    </elevationProfile>\n"
        << "    <lanes>\n"
        << "      <laneSection s=\"0.0\">\n"
        << "        <left><lane id=\"1\" type=\"driving\" level=\"false\"><width sOffset=\"0.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/><roadMark sOffset=\"0.0\" type=\"solid\" color=\"white\" width=\"0.12\"/></lane></left>\n"
        << "        <center><lane id=\"0\" type=\"none\" level=\"false\"><roadMark sOffset=\"0.0\" type=\"solid\" color=\"yellow\" width=\"0.12\"/></lane></center>\n"
        << "        <right><lane id=\"-1\" type=\"driving\" level=\"false\"><width sOffset=\"0.0\" a=\"3.5\" b=\"0.0\" c=\"0.0\" d=\"0.0\"/><roadMark sOffset=\"0.0\" type=\"solid\" color=\"white\" width=\"0.12\"/></lane></right>\n"
        << "      </laneSection>\n"
        << "    </lanes>\n"
        << "    <objects>\n"
        << "      <bridge id=\"bridge_01\" name=\"Overpass_Deck\" type=\"concrete\" s=\"120.0\" length=\"60.0\"/>\n"
        << "    </objects>\n"
        << "  </road>\n"
        << "</OpenDRIVE>\n";
    return xml.str();
}

}  // namespace

bool GenerateAndConvertStandardMaps(const std::string& out_dir,
                                    float tile_size_m,
                                    std::vector<StandardMapEntry>* entries_out,
                                    std::string* error_out) {
    std::error_code ec;
    fs::path root(out_dir);
    fs::create_directories(root, ec);
    if (ec) {
        if (error_out) *error_out = "Unable to create standard maps output dir: " + ec.message();
        return false;
    }

    struct Spec {
        std::string id;
        std::string xml;
    };
    std::vector<Spec> specs = {
        {"Map01", BuildMap01Xodr()},
        {"Map02", BuildMap02Xodr()},
        {"Map03", BuildMap03Xodr()},
        {"Map04", BuildMap04Xodr()},
        {"Map05", BuildMap05Xodr()},
        {"Map06", BuildMap06Xodr()},
    };

    for (const auto& sp : specs) {
        fs::path xodr_path = root / (sp.id + ".xodr");
        {
            std::ofstream ofs(xodr_path);
            if (!ofs.is_open()) {
                if (error_out) *error_out = "Unable to write " + xodr_path.string();
                return false;
            }
            ofs << sp.xml;
        }

        std::string parse_err;
        auto parsed = ParseXodrFile(xodr_path.string(), &parse_err);
        if (!parsed) {
            if (error_out) *error_out = "Failed parsing generated " + sp.id + ": " + parse_err;
            return false;
        }

        MapConvertOptions opts;
        opts.tile_size_m = tile_size_m;
        opts.map_id = sp.id;

        fs::path conv_dir = root / sp.id;
        auto sum = ConvertXodrMapToDirectory(*parsed, xodr_path.string(), conv_dir.string(), opts);
        if (!sum.ok) {
            if (error_out) *error_out = "Failed converting " + sp.id + ": " + sum.error;
            return false;
        }

        if (entries_out) {
            entries_out->push_back({sp.id, xodr_path.string(), conv_dir.string()});
        }
    }

    return true;
}

}  // namespace gs::tools
