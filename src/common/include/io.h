#pragma once
#include <string>
#include <vector>

using namespace std;

class grayScaleImg{
private:
    int width = 0;
    int height = 0;
    vector<unsigned char> pixels;

public:
    grayScaleImg();
    grayScaleImg(int width, int height);

    //files IO
    bool load_img(string const &path);
    bool save_img(string const &path) const;

    //getters
    int getHeight() const { return height; }
    int getWidth()const { return width; }
    int total_pixels() const { return (width * height);}
    bool is_empty() const { return pixels.empty();}
    const vector<unsigned char>& getPixels() const { return pixels;} //read only
    unsigned char* data() { return pixels.data(); }
};