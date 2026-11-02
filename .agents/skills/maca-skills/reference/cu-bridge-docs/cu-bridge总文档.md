# cu-bridge总文档

同步oa-drive时间：2025.11.26 （[https://oa-drive.metax-tech.com/#file\_id=873009929179413585](https://oa-drive.metax-tech.com/#file_id=873009929179413585)）

# 群公告

1  cu-bridge的gitee开源新网址: [https://gitee.com/metax-maca/cu-bridge](https://gitee.com/metax-maca/cu-bridge)

2 cu-bridge已不随maca包发布，请知悉。

3 pip 编译问题的报错，请自行先使用 相关调试手段，进行下初步定位。抛出问题的时候，先确定是cmake还是make阶段，如果cmake，请确定下cmakelist的报错行。如果是make的话，请确定下报错的实际编译命令。

4 如果一些问题编译问题，可以编写一些小case进行尝试复现，请先自行尝试。

5 请内网搜索wiki “CUDA Wrapper Requirement”，了解cu-bridge的一些使用限制和已知问题。

6  jira相关提单，请提给严德政组， 并请关联label  "cu-bridge"，

7 cu-bridge在目前没有做版本管理。会存在gitee上cu-bridge和sdk版本不对应的情况。如果遇到这种情况，请大家优先从内网导出对应版本的cu-bridge包进行尝试安装

8 如果编译过程报错，请先确定编译报错的编译语句。

9  cu-bridge 大家如果在内网获取的话，会有deb rpm和源码，直接从dep/rpm安装也是可以，通过源码安装也是可以。通过源码安装的安装方式请参考 gitees上的指导

10 目前cu-bridge在兼容ccache的时候，可能会存在问题，请先关闭ccache的两步编译，请搜索CCACHE\_NODIRECT等相关背景知识。

# CU-BRIDGE版本快速使用说明

1.  使用前，请先阅读相关wiki，了解工具逻辑。
    
2.  cu-bridge使用方式，参考：
    
    [https://gitee.com/metax-maca/cu-bridge/tree/master/docs/02\_User\_Manual](https://gitee.com/metax-maca/cu-bridge/tree/master/docs/02_User_Manual)
    
3.  如果使用了cmake进行编译，请先安装cuda toolkit。
    
    请在CU-BRIDGE使用前请设置如下变量：
    
    export CUDA\_PATH=/usr/local/cuda  (cuda toolkit的安装路径)
    
    export MACA\_PATH=/opt/maca     (maca安装路径)
    
    export CUCC\_PATH=/opt/maca/tools/cu-bridge   
    
    export PATH=${ CUDA\_PATH}/bin:${ CUCC\_PATH}/tools:${PATH}
    
    设置好环境变量后，请做如下检查：
    
    请使用which nvcc 检查 nvcc的路径，nvcc 应该是cuda的编译器。
    
    请使用which make\_maca 、 which cmake\_maca ，检查cmake\_maca make\_maca是否已在PATH路径中。
    
    请使用 export | grep CUDA\_PATH ，检查 CUDA\_PATH指向cuda toolkit的安装路径。
    
4.  请检查当前用户，在$HOME下是否有权限创建目录。如果没有权限，请先设置
    
    Export WCUDA\_HOME=temp\_dir,用于创建临时目录。
    
5.  为查看原始的编译命令和make\_maca转化后的编译命令，可以export WCUDA\_DEBUG=1
    
6.  对于configure的命令，可以使用pre\_makefile进行包裹。比如原始命令为 configure xxx，可以转化为 pre\_makefile confiugre xxx
    
7.  如果cmake\_maca 执行报错，请先使用cmake/make 命令执行，查看cuda环境下能否正常执行。
    
8.  对于cmake --build 请尽量切换到 对应的make命令。
    
9.  如果执行使用cucc 进行，编译，请将CUDA\_PATH设置为
    
         export CUCC\_PATH=cu-bridge\_install\_dir.
    
        export CUDA\_PATH=${CUCC\_PATH}.
    
10.  如果cmake\_list中将nvcc的绝对路径，用作make阶段的nvcc，可以通过指定使用临时目录下的nvcc作为cmake\_list的使用的nvcc。
    

比如:export CUBRIDGE\_HOME=XXX,

cmake\_maca -DCMAKE\_CUDA\_COMPILER=${CUBRIDGE\_HOME}/cu-bridge/CUDA\_DIR/bin/nvcc ../ 

这里将临时目录下的nvcc指定为cmake阶段需要使用的nvcc.

11.工具对nijia支持有限，如果可以，请尽量转为使用make。

对于cmake\_maca make\_maca 虽然目前为bash脚本。但请不要使用. 进行执行。比如执行“. cmake\_maca”。

# 已知或者不支持的问题

为方便交流，请了解以下知识：

1.  目前 cmake maca 的过程中，使用了真实的cuda如果在cmake阶段，使用nvcc编译一些测试程序（用来定某些特性是否支持)，这个时候，获取的结果对MACA来说不具有参考意义，或者导致编译失败。
    
2.  当设置 WCUDA\_DEBUG=1的候，编泽脚本可能有一些额外的控制台输出，如果makefile中，调用了shell执行了一些编译动作，这个时候可能会导致编译错误。
    
3.  如果是make工程，请在MAKEFILE中，尽量以CUDA\_PATH作为相对路径，进行路径引用，尽量不要使用绝对路径。
    
4.  Cmake\_maca 目前不支持 -DCMAKE\_CXX\_COMPILER=compiler\_wrapper 这种用法。（compiler\_wrapper是客户自己写的，里面的内容，可能无法保证和cu-bridge能够完成工程的编译。）MC3-6719