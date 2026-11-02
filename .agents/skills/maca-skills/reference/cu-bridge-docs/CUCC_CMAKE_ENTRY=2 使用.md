# CUCC\_CMAKE\_ENTRY=2 使用

**NOTE: 如果CUCC\_CMAKE\_ENTRY=2的场景下，cmake\_maca报错，请回退到老的方式（1 安装cudatoolkit，2 去除环境变量CUCC\_CMAKE\_ENTRY=2）**

CUCC\_CMAKE\_ENTRY=2**的使用限制**

*    不支持 使用nvcc的 try\_compile cmake语句。
    
*   cmake中尝试使用nvcc编译某些case,获取的当前设备的信息的操作，都没有意义，也不一定支持
    
*   xxx