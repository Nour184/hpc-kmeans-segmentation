#pragma once
#include <string>
#include <vector>

class grayScaleImg{
private:
    int width = 0;
    int height = 0;
    std::vector<unsigned char> pixels;

public:
    grayScaleImg();
    grayScaleImg(int width, int height);

    //files IO
    bool load_img(std::string const &path);
    bool save_img(std::string const &path) const;

    //getters
    int getHeight() const { return height; }
    int getWidth() const { return width; }
    int total_pixels() const { return (width * height); }
    bool is_empty() const { return pixels.empty(); }
    const std::vector<unsigned char>& getPixels() const { return pixels; } //read only
    unsigned char* data() { return pixels.data(); }
    const unsigned char* data() const { return pixels.data(); }
};