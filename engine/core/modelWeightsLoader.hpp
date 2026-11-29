#pragma once
#include <sys/stat.h>

class ModelWeightsLoader
{
public:
    ModelWeightsLoader(const char *filePath);
    ~ModelWeightsLoader();
    void *operator*() const;

private:
    int fd;
    void *file_memory = nullptr;
    struct stat sb;
};