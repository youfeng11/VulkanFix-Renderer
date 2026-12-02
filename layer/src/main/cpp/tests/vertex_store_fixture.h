#pragma once
static const char *vertex_store_source = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main "main" %vertex %instance %position %outcolor %inpos %incolor
OpDecorate %vertex BuiltIn VertexIndex
OpDecorate %instance BuiltIn InstanceIndex
OpDecorate %position BuiltIn Position
OpDecorate %outcolor Location 0
OpDecorate %inpos Location 0
OpDecorate %incolor Location 1
OpDecorate %data DescriptorSet 0
OpDecorate %data Binding 0
OpDecorate %image DescriptorSet 0
OpDecorate %image Binding 1
OpDecorate %image NonReadable
OpDecorate %Block BufferBlock
OpMemberDecorate %Block 0 Offset 0
OpMemberDecorate %Block 1 Offset 4
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%int = OpTypeInt 32 1
%float = OpTypeFloat 32
%bool = OpTypeBool
%b4 = OpTypeVector %bool 4
%v2 = OpTypeVector %float 2
%v4 = OpTypeVector %float 4
%u4 = OpTypeVector %uint 4
%i2 = OpTypeVector %int 2
%Block = OpTypeStruct %uint %uint
%Image = OpTypeImage %uint 2D 0 0 0 2 R32ui
%ptrimage = OpTypePointer UniformConstant %Image
%ptrblock = OpTypePointer Uniform %Block
%ptruint = OpTypePointer Uniform %uint
%ptrin = OpTypePointer Input %int
%ptrin2 = OpTypePointer Input %v2
%ptrin4 = OpTypePointer Input %v4
%ptrout = OpTypePointer Output %v4
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%hundred = OpConstant %uint 100
%magic = OpConstant %uint 123
%ione = OpConstant %int 1
%itwo = OpConstant %int 2
%fzero = OpConstant %float 0
%fone = OpConstant %float 1
%red = OpConstantComposite %v4 %fone %fzero %fzero %fone
%data = OpVariable %ptrblock Uniform
%image = OpVariable %ptrimage UniformConstant
%vertex = OpVariable %ptrin Input
%instance = OpVariable %ptrin Input
%inpos = OpVariable %ptrin2 Input
%incolor = OpVariable %ptrin4 Input
%position = OpVariable %ptrout Output
%outcolor = OpVariable %ptrout Output
%main = OpFunction %void None %fn
%label = OpLabel
%counter = OpAccessChain %ptruint %data %zero
%old0 = OpAtomicIAdd %uint %counter %one %zero %one
%constantcounter = OpAccessChain %ptruint %data %one
%old = OpAtomicIAdd %uint %constantcounter %one %zero %zero
%ok = OpIEqual %bool %old %magic
%color = OpLoad %v4 %incolor
%ok4 = OpCompositeConstruct %b4 %ok %ok %ok %ok
%finalcolor = OpSelect %v4 %ok4 %color %red
OpStore %outcolor %finalcolor
%pos = OpLoad %v2 %inpos
%x = OpCompositeExtract %float %pos 0
%y = OpCompositeExtract %float %pos 1
%clip = OpCompositeConstruct %v4 %x %y %fzero %fone
OpStore %position %clip
%v = OpLoad %int %vertex
%i = OpLoad %int %instance
%cx = OpISub %int %v %ione
%cy = OpISub %int %i %itwo
%coord = OpCompositeConstruct %i2 %cx %cy
%vu = OpBitcast %uint %v
%iu = OpBitcast %uint %i
%scaled = OpIMul %uint %iu %hundred
%value = OpIAdd %uint %vu %scaled
%texel = OpCompositeConstruct %u4 %value %zero %zero %one
%img = OpLoad %Image %image
OpImageWrite %img %coord %texel
OpReturn
OpFunctionEnd
)";
static const char *vertex_store_geometry = R"(
OpCapability Geometry
OpMemoryModel Logical GLSL450
OpEntryPoint Geometry %main "main" %positions_in %colors_in %position_out %color_out
OpExecutionMode %main Triangles
OpExecutionMode %main Invocations 1
OpExecutionMode %main OutputTriangleStrip
OpExecutionMode %main OutputVertices 3
OpDecorate %InputVertex Block
OpMemberDecorate %InputVertex 0 BuiltIn Position
OpDecorate %OutputVertex Block
OpMemberDecorate %OutputVertex 0 BuiltIn Position
OpDecorate %colors_in Location 0
OpDecorate %color_out Location 0
%void = OpTypeVoid
%main_type = OpTypeFunction %void
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%v4 = OpTypeVector %float 4
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%three = OpConstant %uint 3
%InputVertex = OpTypeStruct %v4
%OutputVertex = OpTypeStruct %v4
%positions = OpTypeArray %InputVertex %three
%colors = OpTypeArray %v4 %three
%in_positions = OpTypePointer Input %positions
%in_colors = OpTypePointer Input %colors
%in_v4 = OpTypePointer Input %v4
%out_position = OpTypePointer Output %OutputVertex
%out_v4 = OpTypePointer Output %v4
%positions_in = OpVariable %in_positions Input
%colors_in = OpVariable %in_colors Input
%position_out = OpVariable %out_position Output
%color_out = OpVariable %out_v4 Output
%main = OpFunction %void None %main_type
%entry = OpLabel
OpBranch %loop
%loop = OpLabel
%index = OpPhi %uint %zero %entry %next %emit_block
%more = OpULessThan %bool %index %three
OpLoopMerge %end %emit_block None
OpBranchConditional %more %emit_block %end
%emit_block = OpLabel
%p = OpAccessChain %in_v4 %positions_in %index %zero
%c = OpAccessChain %in_v4 %colors_in %index
%position = OpLoad %v4 %p
%color = OpLoad %v4 %c
%target = OpAccessChain %out_v4 %position_out %zero
OpStore %target %position
OpStore %color_out %color
OpEmitVertex
%next = OpIAdd %uint %index %one
OpBranch %loop
%end = OpLabel
OpEndPrimitive
OpReturn
OpFunctionEnd
)";
static const char* vertex_store_tess_control = R"(
OpCapability Tessellation
OpMemoryModel Logical GLSL450
OpEntryPoint TessellationControl %main "main" %invocation %patch_size %position_in %position_out %color_in %color_out %gain %outer %inner
OpExecutionMode %main OutputVertices 3
OpDecorate %invocation BuiltIn InvocationId
OpDecorate %patch_size BuiltIn PatchVertices
OpDecorate %PerVertex Block
OpMemberDecorate %PerVertex 0 BuiltIn Position
OpDecorate %color_in Location 0
OpDecorate %color_out Location 0
OpDecorate %gain Location 1
OpDecorate %gain Patch
OpDecorate %outer BuiltIn TessLevelOuter
OpDecorate %outer Patch
OpDecorate %inner BuiltIn TessLevelInner
OpDecorate %inner Patch
OpDecorate %counter DescriptorSet 0
OpDecorate %counter Binding 0
OpDecorate %Counter BufferBlock
OpMemberDecorate %Counter 0 Offset 8
OpDecorate %Amount Block
OpMemberDecorate %Amount 0 Offset 4
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%v4 = OpTypeVector %float 4
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%three = OpConstant %uint 3
%four = OpConstant %uint 4
%fzero = OpConstant %float 0
%fone = OpConstant %float 1
%PerVertex = OpTypeStruct %v4
%InPosition = OpTypeArray %PerVertex %four
%OutPosition = OpTypeArray %PerVertex %three
%InColor = OpTypeArray %v4 %four
%OutColor = OpTypeArray %v4 %three
%Outer = OpTypeArray %float %four
%Inner = OpTypeArray %float %two
%Counter = OpTypeStruct %uint
%Amount = OpTypeStruct %uint
%in_uint = OpTypePointer Input %uint
%in_position = OpTypePointer Input %InPosition
%in_color = OpTypePointer Input %InColor
%in_v4 = OpTypePointer Input %v4
%out_position = OpTypePointer Output %OutPosition
%out_color = OpTypePointer Output %OutColor
%out_v4 = OpTypePointer Output %v4
%out_float = OpTypePointer Output %float
%out_outer = OpTypePointer Output %Outer
%out_inner = OpTypePointer Output %Inner
%counter_block = OpTypePointer Uniform %Counter
%counter_value = OpTypePointer Uniform %uint
%amount_block = OpTypePointer PushConstant %Amount
%amount_value = OpTypePointer PushConstant %uint
%invocation = OpVariable %in_uint Input
%patch_size = OpVariable %in_uint Input
%position_in = OpVariable %in_position Input
%color_in = OpVariable %in_color Input
%position_out = OpVariable %out_position Output
%color_out = OpVariable %out_color Output
%gain = OpVariable %out_float Output
%outer = OpVariable %out_outer Output
%inner = OpVariable %out_inner Output
%counter = OpVariable %counter_block Uniform
%increment = OpVariable %amount_block PushConstant
%main = OpFunction %void None %fn
%entry = OpLabel
%lane = OpLoad %uint %invocation
%in_pos = OpAccessChain %in_v4 %position_in %lane %zero
%pos = OpLoad %v4 %in_pos
%out_pos = OpAccessChain %out_v4 %position_out %lane %zero
OpStore %out_pos %pos
%in_col = OpAccessChain %in_v4 %color_in %lane
%color = OpLoad %v4 %in_col
%out_col = OpAccessChain %out_v4 %color_out %lane
OpStore %out_col %color
%delta_ptr = OpAccessChain %amount_value %increment %zero
%delta = OpLoad %uint %delta_ptr
%cell = OpAccessChain %counter_value %counter %zero
%previous = OpAtomicIAdd %uint %cell %one %zero %delta
OpControlBarrier %two %four %zero
%first = OpIEqual %bool %lane %zero
OpSelectionMerge %end None
OpBranchConditional %first %patch %end
%patch = OpLabel
%other_color = OpAccessChain %out_v4 %color_out %two
%other = OpLoad %v4 %other_color
%green = OpCompositeExtract %float %other 1
OpStore %gain %green
%num = OpLoad %uint %patch_size
%size_matches = OpIEqual %bool %num %three
%level = OpSelect %float %size_matches %fone %fzero
%outside = OpCompositeConstruct %Outer %level %level %level %level
%inside = OpCompositeConstruct %Inner %level %level
OpStore %outer %outside
OpStore %inner %inside
OpBranch %end
%end = OpLabel
OpReturn
OpFunctionEnd
)";
static const char* vertex_store_tess_evaluation = R"(
OpCapability Tessellation
OpMemoryModel Logical GLSL450
OpEntryPoint TessellationEvaluation %main "main" %tess_coord %position_in %color_in %gain %position_out %color_out
OpExecutionMode %main Triangles
OpExecutionMode %main SpacingEqual
OpExecutionMode %main VertexOrderCcw
OpDecorate %tess_coord BuiltIn TessCoord
OpDecorate %PerVertex Block
OpMemberDecorate %PerVertex 0 BuiltIn Position
OpDecorate %color_in Location 0
OpDecorate %gain Location 1
OpDecorate %gain Patch
OpDecorate %position_out BuiltIn Position
OpDecorate %color_out Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%v3 = OpTypeVector %float 3
%v4 = OpTypeVector %float 4
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%three = OpConstant %uint 3
%PerVertex = OpTypeStruct %v4
%Position = OpTypeArray %PerVertex %three
%Color = OpTypeArray %v4 %three
%in_pos = OpTypePointer Input %Position
%in_color = OpTypePointer Input %Color
%in_v3 = OpTypePointer Input %v3
%in_v4 = OpTypePointer Input %v4
%in_float = OpTypePointer Input %float
%out_v4 = OpTypePointer Output %v4
%tess_coord = OpVariable %in_v3 Input
%position_in = OpVariable %in_pos Input
%color_in = OpVariable %in_color Input
%gain = OpVariable %in_float Input
%position_out = OpVariable %out_v4 Output
%color_out = OpVariable %out_v4 Output
%main = OpFunction %void None %fn
%entry = OpLabel
%coords = OpLoad %v3 %tess_coord
%x = OpCompositeExtract %float %coords 0
%y = OpCompositeExtract %float %coords 1
%z = OpCompositeExtract %float %coords 2
%pos0 = OpAccessChain %in_v4 %position_in %zero %zero
%pos1 = OpAccessChain %in_v4 %position_in %one %zero
%pos2 = OpAccessChain %in_v4 %position_in %two %zero
%v0 = OpLoad %v4 %pos0
%v1 = OpLoad %v4 %pos1
%v2 = OpLoad %v4 %pos2
%a = OpVectorTimesScalar %v4 %v0 %x
%b = OpVectorTimesScalar %v4 %v1 %y
%c = OpVectorTimesScalar %v4 %v2 %z
%ab = OpFAdd %v4 %a %b
%position = OpFAdd %v4 %ab %c
OpStore %position_out %position
%color_ptr = OpAccessChain %in_v4 %color_in %zero
%color = OpLoad %v4 %color_ptr
%scale = OpLoad %float %gain
%result = OpVectorTimesScalar %v4 %color %scale
OpStore %color_out %result
OpReturn
OpFunctionEnd
)";
static const char *geometry_store_kernel_source = R"(
OpCapability Geometry
OpMemoryModel Logical GLSL450
OpEntryPoint Geometry %main "main" %input %primitive %invocation %output
OpExecutionMode %main InputPoints
OpExecutionMode %main Invocations 2
OpExecutionMode %main OutputPoints
OpExecutionMode %main OutputVertices 2
OpDecorate %input Location 0
OpDecorate %input Component 2
OpDecorate %output Location 0
OpDecorate %primitive BuiltIn PrimitiveId
OpDecorate %invocation BuiltIn InvocationId
OpDecorate %Buffer BufferBlock
OpMemberDecorate %Buffer 0 Offset 0
OpDecorate %counter DescriptorSet 0
OpDecorate %counter Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%Inputs = OpTypeArray %uint %one
%Buffer = OpTypeStruct %uint
%ptr_input = OpTypePointer Input %Inputs
%ptr_input_u = OpTypePointer Input %uint
%ptr_output = OpTypePointer Output %uint
%ptr_buffer = OpTypePointer Uniform %Buffer
%ptr_buffer_u = OpTypePointer Uniform %uint
%input = OpVariable %ptr_input Input
%primitive = OpVariable %ptr_input_u Input
%invocation = OpVariable %ptr_input_u Input
%output = OpVariable %ptr_output Output
%counter = OpVariable %ptr_buffer Uniform
%main = OpFunction %void None %fn
%entry = OpLabel
%member = OpAccessChain %ptr_buffer_u %counter %zero
%old = OpAtomicIAdd %uint %member %one %zero %one
%point = OpAccessChain %ptr_input_u %input %zero
%value = OpLoad %uint %point
%p = OpLoad %uint %primitive
%i = OpLoad %uint %invocation
%base = OpIAdd %uint %value %p
%sum = OpIAdd %uint %base %i
OpStore %output %sum
OpEmitVertex
OpEndPrimitive
OpStore %output %old
OpEmitVertex
OpReturn
OpFunctionEnd
)";
static const char *geometry_store_vertex_stream_source = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Vertex %main "main" %vertex %instance %position %output
OpDecorate %vertex BuiltIn VertexIndex
OpDecorate %instance BuiltIn InstanceIndex
OpDecorate %position BuiltIn Position
OpDecorate %output Location 0
OpDecorate %output Component 2
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%v4 = OpTypeVector %float 4
%constant = OpConstant %uint 100
%zero = OpConstant %float 0
%one = OpConstant %float 1
%clip = OpConstantComposite %v4 %zero %zero %zero %one
%in_uint = OpTypePointer Input %uint
%out_uint = OpTypePointer Output %uint
%out_vec = OpTypePointer Output %v4
%vertex = OpVariable %in_uint Input
%instance = OpVariable %in_uint Input
%position = OpVariable %out_vec Output
%output = OpVariable %out_uint Output
%main = OpFunction %void None %fn
%entry = OpLabel
%v = OpLoad %uint %vertex
%i = OpLoad %uint %instance
%base = OpIMul %uint %i %constant
%word = OpIAdd %uint %base %v
OpStore %position %clip
OpStore %output %word
OpReturn
OpFunctionEnd
)";
static const char *geometry_color_fragment = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %input %output
OpExecutionMode %main OriginUpperLeft
OpDecorate %input Location 0
OpDecorate %output Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%v4 = OpTypeVector %float 4
%in = OpTypePointer Input %v4
%out = OpTypePointer Output %v4
%input = OpVariable %in Input
%output = OpVariable %out Output
%main = OpFunction %void None %fn
%entry = OpLabel
%color = OpLoad %v4 %input
OpStore %output %color
OpReturn
OpFunctionEnd
)";
static const char *vertex_store_fragment = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %color %output
OpExecutionMode %main OriginUpperLeft
OpDecorate %color Location 0
OpDecorate %output Location 0
OpDecorate %data DescriptorSet 0
OpDecorate %data Binding 0
OpDecorate %Buffer BufferBlock
OpMemberDecorate %Buffer 0 Offset 0
OpMemberDecorate %Buffer 1 Offset 4
OpMemberDecorate %Buffer 0 NonWritable
OpMemberDecorate %Buffer 1 NonWritable
OpDecorate %Push Block
OpMemberDecorate %Push 0 Offset 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%v4 = OpTypeVector %float 4
%Buffer = OpTypeStruct %uint %uint
%Push = OpTypeStruct %float
%ptrbuffer = OpTypePointer Uniform %Buffer
%ptruint = OpTypePointer Uniform %uint
%ptrpush = OpTypePointer PushConstant %Push
%ptrfloat = OpTypePointer PushConstant %float
%ptrin = OpTypePointer Input %v4
%ptrout = OpTypePointer Output %v4
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%magic = OpConstant %uint 123
%fzero = OpConstant %float 0
%data = OpVariable %ptrbuffer Uniform
%push = OpVariable %ptrpush PushConstant
%color = OpVariable %ptrin Input
%output = OpVariable %ptrout Output
%main = OpFunction %void None %fn
%label = OpLabel
%sentinel = OpAccessChain %ptruint %data %one
%actual = OpLoad %uint %sentinel
%descriptor_ok = OpIEqual %bool %actual %magic
%push_value = OpAccessChain %ptrfloat %push %zero
%gain = OpLoad %float %push_value
%scale = OpSelect %float %descriptor_ok %gain %fzero
%value = OpLoad %v4 %color
%scaled = OpVectorTimesScalar %v4 %value %scale
OpStore %output %scaled
OpReturn
OpFunctionEnd
)";
