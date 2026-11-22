// SVColor input adapter. Rendering and UI are the unmodified EasyColor tool.
#include "pose_visualizer.h"
#include <pcl/io/pcd_io.h>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>

using Cloud = pcl::PointCloud<pcl::PointXYZRGB>;

Cloud::Ptr loadCloud(const std::string& path) {
  pcl::PCLPointCloud2 raw;
  if (pcl::io::loadPCDFile(path, raw) != 0 || raw.is_bigendian)
    throw std::runtime_error("Cannot load little-endian PCD: " + path);
  std::map<std::string, pcl::PCLPointField> fields;
  for (const auto& field : raw.fields) fields[field.name] = field;
  for (const std::string name : {"x", "y", "z", "rgb"})
    if (!fields.count(name) || fields[name].offset + 4 > raw.point_step)
      throw std::runtime_error("Missing or invalid PCD field " + name);
  for (const std::string name : {"x", "y", "z"})
    if (fields[name].datatype != pcl::PCLPointField::FLOAT32)
      throw std::runtime_error("Expected float32 PCD coordinates");
  // Packed rgb may be UINT32 (SVColor) or FLOAT32 (PCL). Preserve its bits.
  if (fields["rgb"].datatype != pcl::PCLPointField::UINT32 &&
      fields["rgb"].datatype != pcl::PCLPointField::FLOAT32)
    throw std::runtime_error("Expected packed 32-bit PCD rgb");
  Cloud::Ptr cloud(new Cloud);
  cloud->reserve(static_cast<size_t>(raw.width) * raw.height);
  for (size_t row = 0; row < raw.height; ++row) {
    for (size_t col = 0; col < raw.width; ++col) {
      const size_t offset = row * raw.row_step + col * raw.point_step;
      if (offset + raw.point_step > raw.data.size())
        throw std::runtime_error("Truncated PCD");
      const auto* data = raw.data.data() + offset;
      pcl::PointXYZRGB point;
      std::memcpy(&point.x, data + fields["x"].offset, 4);
      std::memcpy(&point.y, data + fields["y"].offset, 4);
      std::memcpy(&point.z, data + fields["z"].offset, 4);
      std::memcpy(&point.rgba, data + fields["rgb"].offset, 4);
      if (std::isfinite(point.x) && std::isfinite(point.y) && std::isfinite(point.z))
        cloud->push_back(point);
    }
  }
  if (cloud->empty()) throw std::runtime_error("Empty point cloud: " + path);
  std::cout << "Loaded " << path << ": " << cloud->size() << " points; first RGB="
            << int(cloud->front().r) << "," << int(cloud->front().g) << ","
            << int(cloud->front().b) << std::endl;
  return cloud;
}

std::vector<easycolor::CameraPose> loadPoses(const std::string& path) {
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("Cannot open poses: " + path);
  std::vector<easycolor::CameraPose> poses;
  std::string line;
  while (std::getline(stream,line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos || line[0]=='#') continue;
    std::istringstream values(line);
    int index; double timestamp; easycolor::CameraPose pose;
    if (!(values >> index >> timestamp)) throw std::runtime_error("Invalid pose row");
    for (int row=0;row<3;++row) for(int col=0;col<3;++col)
      if (!(values >> pose.R(row,col))) throw std::runtime_error("Invalid rotation");
    if (!(values >> pose.t.x() >> pose.t.y() >> pose.t.z()) ||
        !pose.R.allFinite() || !pose.t.allFinite()) throw std::runtime_error("Invalid translation");
    poses.push_back(pose);
  }
  if (poses.empty()) throw std::runtime_error("Empty poses: " + path);
  std::cout << "Loaded " << path << ": " << poses.size() << " cameras; first center="
            << poses.front().getCenter().transpose() << std::endl;
  return poses;
}

int main(int argc, char** argv) {
  try {
    std::map<std::string,std::string> args;
    bool validateOnly=false;
    for (int i=1;i<argc;++i) {
      const std::string key=argv[i];
      if (key=="--validate-only") { validateOnly=true; continue; }
      if (key=="--help") {
        std::cout << "--cloud-init PCD --cloud-final PCD --pose-init TXT --pose-final TXT [--validate-only]" << std::endl;
        return 0;
      }
      if (i+1>=argc) throw std::runtime_error("Missing argument for " + key);
      args[key]=argv[++i];
    }
    for(const auto* key:{"--cloud-init","--cloud-final","--pose-init","--pose-final"})
      if(!args.count(key)) throw std::runtime_error(std::string("Required: ")+key);
    auto initial=loadCloud(args.at("--cloud-init"));
    auto final=loadCloud(args.at("--cloud-final"));
    auto posesInitial=loadPoses(args.at("--pose-init"));
    auto posesFinal=loadPoses(args.at("--pose-final"));
    if(posesInitial.size()!=posesFinal.size()) throw std::runtime_error("Camera counts differ");
    if(validateOnly) { std::cout << "Input validation passed (no window opened)." << std::endl; return 0; }
    easycolor::PoseVisualizer viewer;
    if(!viewer.init(1600,900,"SVColor - EasyColor PoseVisualizer (initial / optimized)"))
      throw std::runtime_error("Cannot initialize native viewer; run in a desktop session with DISPLAY");
    viewer.setCameraPoses(posesInitial,posesFinal);
    viewer.setPointCloud(initial,final);
    viewer.setStageVisibility(true,false,true);
    viewer.setPointCloudAppearance(2.f,.1f,.1f,.1f);
    viewer.setBackgroundColor(.05f,.05f,.08f,1.f);
    viewer.run();
    viewer.shutdown();
    return 0;
  } catch(const std::exception& error) {
    std::cerr << "SVColor EasyColor viewer: " << error.what() << std::endl;
    return 1;
  }
}
