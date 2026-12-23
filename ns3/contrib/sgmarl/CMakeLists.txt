find_package(Torch REQUIRED)
find_package(yaml-cpp REQUIRED)

set(source_files
    model/sgmarl-common.cc
    model/sr-header.cc
    model/rlsr-routing.cc
    model/backup-tag.cc
    model/neighbor-table.cc
    model/sgmarl-routing.cc
    model/qlearning-routing.cc
    helper/rlsr-helper.cc
    helper/sgmarl-helper.cc
    helper/qlearning-helper.cc
)

set(header_files
    model/sgmarl-common.h
    model/sr-header.h
    model/rlsr-routing.h
    model/backup-tag.h
    model/neighbor-table.h
    model/sgmarl-routing.h
    model/qlearning-routing.h
    helper/rlsr-helper.h
    helper/sgmarl-helper.h
    helper/qlearning-helper.h
)

set(libraries_to_link
    ${libcore} ${libnetwork} ${libinternet} ${libwifi} ${libmobility}
    ${libpoint-to-point} ${libapplications} ${libflow-monitor}
    ${libtraffic-control} ${libolsr} ${libaodv}
    ${TORCH_LIBRARIES} yaml-cpp
)
if(TARGET ${libai})
    list(APPEND libraries_to_link ${libai})
endif()

build_lib(
    LIBNAME sgmarl
    SOURCE_FILES ${source_files}
    HEADER_FILES ${header_files}
    LIBRARIES_TO_LINK ${libraries_to_link}
)
target_include_directories(${libsgmarl} PUBLIC ${TORCH_INCLUDE_DIRS})
