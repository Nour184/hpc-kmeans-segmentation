#include "io.h"
#include <filesystem>
#include <iostream>

//required by the external library
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_ONLY_PNM
#define STBI_ONLY_TGA
#define STBI_MAX_DIMENSIONS 16384
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

grayScaleImg::grayScaleImg(){}

grayScaleImg::grayScaleImg(int width, int height){
    if (width <= 0 || height <= 0) {
        return; 
    }
    this->width = width;
    this->height = height;
    pixels.assign(static_cast<size_t>(this->width) * this->height, 0);
} 

bool grayScaleImg::load_img(std::string const &path){

    int w = 0, h = 0, origChannels = 0;
    // STBI_grey (1) automatically converts RGB/RGBA inputs to 1-channel grayscale
    unsigned char* raw = stbi_load(path.c_str(), &w, &h, &origChannels, STBI_grey);
    if (!raw) {
        std::cerr << "Failed to load image '" << path << "': " << stbi_failure_reason() << '\n';
        return false;
    }
    width = w;
    height = h;
    pixels.assign(raw, raw + static_cast<size_t>(w) * h);

    stbi_image_free(raw);// for the ext. library
    return true;
}

bool grayScaleImg::save_img(std::string const &path) const{

    if (width <= 0 || height <= 0 || pixels.size() != static_cast<size_t>(width) * height) {
        std::cerr << "Invalid image buffer; cannot save '" << path << "'.\n";
        return false;
    }

    std::filesystem::path outPath(path);
    if (outPath.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(outPath.parent_path(), ec);
        if (ec) {
            std::cerr << "Failed to create output directory '" << outPath.parent_path().string()
                      << "': " << ec.message() << '\n';
            return false;
        }
    }

    int is_good = stbi_write_png(path.c_str(), width, height, 1, pixels.data(), width);
    if (!is_good) {
        std::cerr << "Failed to write PNG '" << path << "'.\n";
        return false;
    }
    return true;
}