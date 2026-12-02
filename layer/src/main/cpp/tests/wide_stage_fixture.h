#pragma once

inline constexpr char wide_stage_vertex[] = R"(
OpCapability Shader
OpCapability Float64
OpCapability Int64
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main "main" %value %tag %neighbor
OpDecorate %value Location 3
OpDecorate %tag Location 5
OpDecorate %neighbor Location 6
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%ulong = OpTypeInt 64 0
%double = OpTypeFloat 64
%pair = OpTypeVector %uint 2
%wide = OpTypeVector %double 3
%pwide = OpTypePointer Output %wide
%ptag = OpTypePointer Output %ulong
%puint = OpTypePointer Output %uint
%lo0 = OpConstant %uint 0x01234567
%hi0 = OpConstant %uint 0x3ff00000
%lo1 = OpConstant %uint 0x10203040
%hi1 = OpConstant %uint 0xc0000000
%lo2 = OpConstant %uint 0x89abcdef
%hi2 = OpConstant %uint 0x40080000
%p0 = OpConstantComposite %pair %lo0 %hi0
%p1 = OpConstantComposite %pair %lo1 %hi1
%p2 = OpConstantComposite %pair %lo2 %hi2
%lo_tag = OpConstant %uint 0x99aabbcc
%hi_tag = OpConstant %uint 0xddeeff10
%tag_bits = OpConstantComposite %pair %lo_tag %hi_tag
%sentinel = OpConstant %uint 77
%value = OpVariable %pwide Output
%tag = OpVariable %ptag Output
%neighbor = OpVariable %puint Output
%main = OpFunction %void None %fn
%entry = OpLabel
%d0 = OpBitcast %double %p0
%d1 = OpBitcast %double %p1
%d2 = OpBitcast %double %p2
%vec = OpCompositeConstruct %wide %d0 %d1 %d2
%id = OpBitcast %ulong %tag_bits
OpStore %value %vec
OpStore %tag %id
OpStore %neighbor %sentinel
OpReturn
OpFunctionEnd
)";

inline constexpr char wide_stage_geometry[] = R"(
OpCapability Geometry
OpCapability Float64
OpCapability Int64
OpMemoryModel Logical GLSL450
OpEntryPoint Geometry %main "main" %value %tag %neighbor %out %outtag %outneighbor
OpExecutionMode %main InputPoints
OpExecutionMode %main Invocations 1
OpExecutionMode %main OutputPoints
OpExecutionMode %main OutputVertices 1
OpDecorate %value Location 4
OpDecorate %tag Location 5
OpDecorate %neighbor Location 6
OpDecorate %out Location 1
OpDecorate %outtag Location 2
OpDecorate %outneighbor Location 3
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%ulong = OpTypeInt 64 0
%double = OpTypeFloat 64
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%ai = OpTypeArray %double %one
%at = OpTypeArray %ulong %one
%au = OpTypeArray %uint %one
%pai = OpTypePointer Input %ai
%pat = OpTypePointer Input %at
%pau = OpTypePointer Input %au
%pi = OpTypePointer Input %double
%pt = OpTypePointer Input %ulong
%pu = OpTypePointer Input %uint
%po = OpTypePointer Output %double
%pot = OpTypePointer Output %ulong
%pou = OpTypePointer Output %uint
%value = OpVariable %pai Input
%tag = OpVariable %pat Input
%neighbor = OpVariable %pau Input
%out = OpVariable %po Output
%outtag = OpVariable %pot Output
%outneighbor = OpVariable %pou Output
%main = OpFunction %void None %fn
%entry = OpLabel
%src = OpAccessChain %pi %value %zero
%v = OpLoad %double %src
%tagp = OpAccessChain %pt %tag %zero
%id = OpLoad %ulong %tagp
%neighborp = OpAccessChain %pu %neighbor %zero
%next = OpLoad %uint %neighborp
OpStore %out %v
OpStore %outtag %id
OpStore %outneighbor %next
OpEmitVertex
OpEndPrimitive
OpReturn
OpFunctionEnd
)";

inline constexpr char wide_stage_tess_control[] = R"(
OpCapability Tessellation
OpCapability Float64
OpCapability Int64
OpMemoryModel Logical GLSL450
OpEntryPoint TessellationControl %main "main" %value %tag %neighbor %lane %out %outtag %outneighbor
OpExecutionMode %main OutputVertices 1
OpDecorate %value Location 3
OpDecorate %tag Location 5
OpDecorate %neighbor Location 6
OpDecorate %lane BuiltIn InvocationId
OpDecorate %out Location 7
OpDecorate %outtag Location 10
OpDecorate %outtag Patch
OpDecorate %outneighbor Location 11
OpDecorate %outneighbor Patch
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%int = OpTypeInt 32 1
%ulong = OpTypeInt 64 0
%double = OpTypeFloat 64
%wide = OpTypeVector %double 3
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%ai = OpTypeArray %wide %one
%at = OpTypeArray %ulong %one
%au = OpTypeArray %uint %one
%pai = OpTypePointer Input %ai
%pat = OpTypePointer Input %at
%pau = OpTypePointer Input %au
%pi = OpTypePointer Input %wide
%pt = OpTypePointer Input %ulong
%pu = OpTypePointer Input %uint
%pl = OpTypePointer Input %int
%pao = OpTypePointer Output %ai
%po = OpTypePointer Output %wide
%pot = OpTypePointer Output %ulong
%pou = OpTypePointer Output %uint
%value = OpVariable %pai Input
%tag = OpVariable %pat Input
%neighbor = OpVariable %pau Input
%lane = OpVariable %pl Input
%out = OpVariable %pao Output
%outtag = OpVariable %pot Output
%outneighbor = OpVariable %pou Output
%main = OpFunction %void None %fn
%entry = OpLabel
%index = OpLoad %int %lane
%src = OpAccessChain %pi %value %index
%v = OpLoad %wide %src
%dst = OpAccessChain %po %out %index
%tagp = OpAccessChain %pt %tag %zero
%id = OpLoad %ulong %tagp
%neighborp = OpAccessChain %pu %neighbor %zero
%next = OpLoad %uint %neighborp
OpStore %dst %v
OpStore %outtag %id
OpStore %outneighbor %next
OpReturn
OpFunctionEnd
)";

inline constexpr char wide_stage_tess_evaluation[] = R"(
OpCapability Tessellation
OpCapability Float64
OpCapability Int64
OpMemoryModel Logical GLSL450
OpEntryPoint TessellationEvaluation %main "main" %value %tag %neighbor %outtag %out %outneighbor
OpExecutionMode %main Triangles
OpExecutionMode %main SpacingEqual
OpExecutionMode %main VertexOrderCcw
OpDecorate %value Location 7
OpDecorate %tag Location 10
OpDecorate %tag Patch
OpDecorate %neighbor Location 11
OpDecorate %neighbor Patch
OpDecorate %outtag Location 0
OpDecorate %out Location 1
OpDecorate %outneighbor Location 3
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%ulong = OpTypeInt 64 0
%double = OpTypeFloat 64
%wide = OpTypeVector %double 3
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%ai = OpTypeArray %wide %one
%pai = OpTypePointer Input %ai
%pi = OpTypePointer Input %wide
%pt = OpTypePointer Input %ulong
%pu = OpTypePointer Input %uint
%po = OpTypePointer Output %wide
%pot = OpTypePointer Output %ulong
%pou = OpTypePointer Output %uint
%value = OpVariable %pai Input
%tag = OpVariable %pt Input
%neighbor = OpVariable %pu Input
%outtag = OpVariable %pot Output
%out = OpVariable %po Output
%outneighbor = OpVariable %pou Output
%main = OpFunction %void None %fn
%entry = OpLabel
%src = OpAccessChain %pi %value %zero
%v = OpLoad %wide %src
%id = OpLoad %ulong %tag
%next = OpLoad %uint %neighbor
OpStore %outtag %id
OpStore %out %v
OpStore %outneighbor %next
OpReturn
OpFunctionEnd
)";
