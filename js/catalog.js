window.blogCatalog = [
 {
  "title": "GPU 硬件基础：一个 Triton 程序在显卡上怎么跑？",
  "url": "/ai-infra/gpu-hardware-basics.html",
  "date": "2026-12-30",
  "excerpt": "从 1024 个元素和 4 个 warp 说起，分清 SM、线程、寄存器和显存。切换访问步长，看一个 warp 读取 32 个数需要多少个内存段。",
  "category": "AI Infra",
  "tags": [
   "AI Infra",
   "Triton",
   "GPU"
  ],
  "series": "Triton",
  "series_order": 1,
  "body": "1024 个元素，为什么只用 128 个线程？ 第一次读 向量加法 的启动代码，我会先把两个数字圈出来。 BLOCK_SIZE=1024 决定一块数据有多大， num_warps=4 决定用多少组线程协作。它们的单位不同。 BLOCK_SIZE = 1024 grid = (triton.cdiv(N, BLOCK_SIZE),) vector_add_kernel[grid](a, b, c, N, BLOCK_SIZE=BLOCK_SIZE, num_warps=4) 假设 N = 2500。CPU 上的 Python 代码算出 grid = (3,)，向 GPU 提交一次 kernel 启动请求。GPU 要完成三个 program 实例，分别负责一段输出。把数组在 1024 和 2048 两处切开，就能画出分工。 program 0 0 – 1023 1024 / 1024 program 1 1024 – 2047 1024 / 1024 program 2 2048 – 2499 452 / 1024 蓝色是有效元素，斜线是尾块中需要屏蔽的 572 个位置。编号只表示分工，执行次序由 GPU 决定。 下文以 NVIDIA T4 上常见的单线程块配置为例。每个 program 对应一个 CUDA 线程块（block），一个 warp 含 32 个线程。4 个 warp 一共 128 个线程，处理一个完整块时，平均每个线程负责 1024 ÷ 128 = 8 个输出。具体是哪 8 个，由编译器选择的数据布局决定。 线程块在哪里执行？ 一张 GPU 上有多个流式多处理器（Streaming Multiprocessor，简称 SM）。线程块被分派到某个 SM，SM 为它分配寄存器和共享内存等资源。只要资源够，一个 SM 可以同时容纳多个线程块。 program_id(0) 给出的是这块工作在网格中的编号，无法据此判断物理 SM 编号。 读到的名字 对应的问题 在本例中 grid 整次启动有多少份工作？ 3 个 program program / block 一份工作覆盖哪些数据？ 最多 1024 个输出位置 warp 硬件以多大一组调度线程？ 每组 32 个线程，每个 block 有 4 组 lane 一个线程在 warp 内排第几？ 编号 0 到 31，每个 warp 都有这组编号 SM 哪些硬件执行这些工作？ 由调度器分配，3 个 block 可以落到不同 SM 上 一个 warp 发出的加载请求还在等数据时，SM 可以调度另一个已经准备好的 warp。这就是用并行工作隐藏等待时间。这里只有 3 个 block，即使每个都分到不同的 SM，也最多让 3 个 SM 同时做这道题。小数组很适合检查下标，很难用来测出整张卡的吞吐上限。 从显存读进来，数据放在哪里？ 看这一行 x = tl.load(a + offs, mask=valid, other=0.0) 。这里的 a 指向 GPU 上已经存在的张量。执行加载时，硬件根据地址查找数据，命中缓存就能省去更远的一次访问。把它和 Python 里的 tensor.to(\"cuda\") 分开看，后者在输入位于 CPU 时才涉及这次主机到设备的拷贝。 存储位置 谁能用 读代码时怎么理解 寄存器 单个线程 常用于保存正在计算的值，例如累加器的一部分。临时值太多时可能溢出到 local memory。 共享内存 这里由同一 block 的线程共享 适合交换或复用一块数据。编译器可以按需安排中转，普通加载可以直接得到供计算使用的值。 L1 / L2 缓存 L1 靠近各自的 SM，L2 由多个 SM 共享 硬件管理，具体访问路径受架构与缓存策略影响。重复读同一地址可能命中缓存。 显存（DRAM） 设备上的各个 SM 存放输入、输出等大张量。 T4 采用 16 GB GDDR6 ，另一些 GPU 使用 HBM。 例如矩阵乘法中的 acc 形状为 64 × 64，用 FP32 累加，共 16 KiB 的逻辑数据。这块数据由许多线程协作维护。单看 tl.zeros 这一行，既算不出每个线程最终使用多少个寄存器，也无法断定它分配了 16 KiB 共享内存。 动手试试合并访存 设一个 warp 的 32 个线程各读一个不同的 FP32，每个数占 4 字节。按 NVIDIA 对计算能力 6.0 及以上设备的说明 ，可以数一数一次全局加载覆盖了多少个对齐的 32 字节段。一个段正好放 8 个 FP32。试着只把起点往右挪一个数，看看最后一个线程会读到哪里。 步长 1 · 连续 2 · 隔一个 4 8 · 每段一个 起点 0 · 已对齐 1 · 偏移 4 B 每组 8 格代表一个 32 B 段，数字是发起读取的 lane 编号。灰格表示这条指令没有用到的位置。 连续且对齐时占 4 段，起点偏移一个元素后占 5 段。启用 JavaScript 可切换布局。 连续且对齐时，线程 0 到 7 读完第一段，线程 8 到 15 读完第二段，依此类推，正好用满 4 段。起点改成 1 后，下标 32 落到第 5 段，利用率变成 128 ÷ 160 = 80%。步长改成 8，每个线程都进入新的一段，利用率只剩 12.5%。 这个百分比能预测耗时吗？ 它只表示本条指令需要的字节占所覆盖内存段的比例。相邻 warp 可能复用缓存中的数据，硬件还能把等待时间与计算重叠。段数增加到 8 倍，不能直接推断整个 kernel 慢了 8 倍。 向量加法看带宽，矩阵乘法看复用 算 c[i] = a[i] + b[i] ，每个 FP32 输出需要读 8 B、写 4 B，只做一次浮点加法。对 2500 万个元素，按算法计算的数据量是 300 MB。假设预热后用 GPU 计时得到 1.5 ms，有效带宽就是 300 MB ÷ 0.0015 s = 200 GB/s。这里用十进制单位，时间是演算示例。 再看 矩阵乘法 的一轮。A 块是 64 × 32，B 块是 32 × 64，共读入 4096 个 FP32，即 16 KiB。每个 A 元素可以参与 64 个输出的计算。把一次乘加记成两次浮点运算，整轮有 2 × 64 × 64 × 32 = 262144 FLOP。只计算本轮两块输入、忽略最后写回时，每字节对应 16 FLOP。这种复用让计算单元有更多工作可做。 Tensor Core 是专门做矩阵乘加的硬件。能否用上它，取决于 GPU 架构、输入类型、精度设置和编译结果。看到 tl.dot 时，先确认这些条件，再去看生成的指令。 第一次调参，先固定数据量 在同一张卡上固定输入形状和类型，先用 PyTorch 对照输出，单独检查尾块。 固定每块 1024 个元素，分别试 2、4、8 个 warp。网格大小不变，块内协作线程数变成 64、128、256。 先预热，排除首次编译。用 GPU 事件重复计时，读取结果前等待事件完成，记录中位耗时和有效带宽。 如果更多 warp 反而慢了，再看寄存器、共享内存和驻留 warp 数。占用率指 SM 上活跃 warp 数与硬件允许的最大值之比。它反映可供调度的并行度，最终要比较的仍是耗时。 接着读 《Triton 语法与 GPU 硬件》 ，沿用 2500 个元素的分块，在同一个算子里跟踪加载、计算和写回。硬件分工可对照 CUDA 编程模型 ，启动参数见 Triton Config 。",
  "alias": "AIInfra 推理 "
 },
 {
  "title": "Triton 语法与 GPU 硬件：从 Grid、Block 到寄存器和缓存",
  "url": "/ai-infra/triton-basics.html",
  "date": "2026-12-30",
  "excerpt": "先对照常用语法理解线程分工、寄存器、共享内存、L1、L2 和 HBM，再用一个乘二加一的算子，跟踪 2500 个元素如何分块、读取、计算和写回。",
  "category": "AI Infra",
  "tags": [
   "AI Infra",
   "Triton",
   "GPU"
  ],
  "series": "Triton",
  "series_order": 2,
  "body": "概念一 谁来执行这段代码？ Triton 让你用 Python 语法描述一整块数据的运算。读 Triton 时，先把两件事分开。 执行 看一份工作怎样分给一组线程， 存储 看线程怎样取到数据、用完后把结果放在哪。本文以 NVIDIA GPU 上常规的 Triton kernel 为例，采用一个 program 对应一个 CUDA 线程块的配置，暂不涉及多线程块集群和 warp 特化。 kernel[grid](...) 一次启动 Grid 全部 program 实例 tl.program_id(0) 选中一份工作 Block / CTA 一个 SM 承接整个线程块 num_warps 块内如何协作 Warp 每组 32 个线程 tl.arange(0, BLOCK) 生成逻辑下标 Thread / Lane 编译器把元素分配给各线程 从上到下看一次启动的分工。最后一行的下标属于数据，lane 编号属于线程，两者可以有不同的数量。 Kernel 是一段能在 GPU 上执行的函数。Python 在主机端准备张量、计算网格大小，然后提交启动请求。GPU 会执行许多份相同的函数体，每一份叫一个 program 实例 。它用自己的编号计算负责的地址。 Grid 是所有实例组成的网格。 grid=(P,) 表示一维网格， grid=(P, Q) 表示两维，共 P × Q 个实例。 tl.program_id(axis) 取当前坐标， tl.num_programs(axis) 取这一轴的长度。坐标只标识工作，执行先后顺序由硬件调度。 SM （流式多处理器）是执行工作的硬件，内部有寄存器文件、计算单元、warp 调度器和片上存储。CUDA 线程块分配到某个 SM 后，由块内的多个 warp 协作执行。一个 SM 能同时容纳多少块，还要看线程数、寄存器和共享内存等资源。 代码里两个 block 容易混淆 BLOCK 是作者给编译期参数起的名字。用它构造 tl.arange 时，它表示一块数据包含的 逻辑元素数 。CUDA block 指一组 线程 ，本文配置下每块线程数为 num_warps × 32 。在 Triton 里写下整块数据的运算，编译器负责给线程分配元素。 概念二 数据在哪里？ 先看一个普通的全局内存读取。 X 是指向 GPU 张量的指针， offs 是元素偏移， X + offs 得到一组地址。执行 x = tl.load(X + offs) 后， x 才是可以参与计算的值。 指针决定读什么位置，缓存状态影响从哪里取到数据。 加载策略 .ca 允许各级缓存 .cg 绕过 L1 假设数据来自 L1 L2 显存 x = tl.load(X + offs, cache_modifier=\".ca\") GPU 显存 HBM / GDDR 设备内存 多个 SM 共享 L2 二级缓存 当前 SM L1 一级缓存 各线程 寄存器 参与计算 若两级缓存都未命中，需要向显存请求数据。 高亮显示一次普通读取中涉及的层级。按返回数据的方向排列，图中选择的是假设情形，实际命中情况需通过性能分析工具观察。 硬件位置 在代码里看哪里 能直接控制什么？ 显存 · HBM / GDDR torch.empty_like(x) 、指针 X 和 Y 为 GPU 张量申请空间，指定读写地址和数据类型。使用哪种显存取决于显卡。 L2 tl.load(..., cache_modifier=\".cg\") 提示加载绕过 L1，在 L2 层缓存。安排相邻 program 复用数据也可能改善 L2 命中。 L1 tl.load(..., cache_modifier=\".ca\") 允许使用包括 L1 在内的各级缓存。无法指定某个张量常驻 L1。 共享内存 tl.sum 、 tl.dot 、布局变换 通过块形状和协作方式影响数据交换需求。这些操作是否使用共享内存由具体实现决定。 寄存器 x = tl.load(...) 、算术结果、累加器 通过块大小、数据类型和同时保留的值影响寄存器压力。物理寄存器由编译器分配。 显存、L2 和 L1 显存 保存设备上的大张量。全局内存是程序看到的地址空间，HBM（High Bandwidth Memory，高带宽内存）和 GDDR 是两种显存技术。 H100 SXM 使用 HBM3 ，本站 LeetGPU 文章里的 T4 使用 GDDR6 。两者都可以写同样的指针加偏移语法。 L2 由多个 SM 共享。同一张量的一部分被不同线程块反复读取时，后来的读取可能在 L2 命中，省下一次显存访问。 L1 靠近执行线程的 SM，局部重复访问可能直接在这里命中。单次 tl.load 可以拆成多条硬件指令，一个数据块中的不同地址也可能在不同层级命中。 cache_modifier 在 NVIDIA 后端给出缓存策略提示。 \".ca\" 允许各级缓存， \".cg\" 请求绕过 L1、在 L2 层缓存。默认空字符串交给后端处理。指定策略无法锁定数据位置，也不能保证下次命中。图中切换到 .cg 时，L1 命中选项会停用。 寄存器和共享内存 寄存器 供线程保存计算中的值。源码中的 offs 、 x 和乘加结果都可能用到寄存器。编译器可以合并运算、消掉临时量，或在旧值用完后复用同一个寄存器。若同时活跃的值过多，部分值可能溢出到线程私有的 local memory，产生额外访存。因此数 Python 变量无法得到寄存器数量。 共享内存（shared memory） 是线程块内交换数据的片上空间。L1 由硬件自动缓存，shared memory 则存放程序或编译器安排的中间数据。在 A100 等架构 上，两者共享一部分物理存储资源，使用方式仍然不同。普通逐元素运算可以直接用寄存器中的值计算，无需先经过共享内存。 写回结果时发生了什么？ tl.store(Y + offs, y, mask=valid) 更新有效位置对应的全局内存。完成写入不等于数据当场落到 HBM，缓存可能先接收写入，再由硬件安排后续写回。加载和存储各有一套 缓存修饰符 ，例如 .ca 用于加载。 常用语法与硬件对照 下面按写 kernel 的顺序整理常用指令。先判断这行代码是在描述形状、计算地址，还是在发起真正的访存，再看它可能消耗什么硬件资源。 常用写法 软件层的意思 对应的硬件行为或限制 @triton.jit 将函数交给 Triton 即时编译。 为目标 GPU 生成代码，同一段源码可以编译出不同的指令和资源用量。 BLOCK: tl.constexpr 在编译时确定形状等参数。 块大小影响工作量和数据布局，扩大块可能增加寄存器压力。 triton.cdiv(N, BLOCK) 在主机端做向上取整的除法。 用于设定 grid 大小，多出来的位置由尾块掩码保护。 kernel[grid](...) num_warps 指定启动网格和每个 program 使用的 warp 数。 前者决定实例总数，后者影响每个线程块的线程数与资源占用。 tl.program_id(0) tl.num_programs(0) 读取当前实例编号和该轴实例总数。 对应网格坐标和大小，不能用来获取 SM 编号。 tl.arange(0, BLOCK) 生成从 0 到 BLOCK − 1 的下标，常用 2 的幂作块长。 逻辑下标可由线程编号和算术生成，无需从显存读入一整张下标表。 X + offs * stride 按元素计算地址，stride 是相邻元素的间隔。 同一 warp 访问相邻且对齐的地址通常更容易合并访存。FP32 的一个元素占 4 B。 tl.load(..., mask=m, other=0.) 只读有效位置，其他位置用 0 占位。 有效地址才需要读取。是否访问显存取决于缓存和访问方式。 tl.where(m, a, b) 在两个已求值的结果间逐元素选择。 两边的表达式都可能产生访存。要防止越界，应把 mask 直接传给 load 或 store。 tl.store(..., mask=m) 向有效地址写入结果。 屏蔽位置没有写请求。多块并发时需确保各块写入范围符合算法要求。 归约、广播和矩阵指令 逐元素计算只依赖当前元素。遇到归约、矩阵乘法或布局变换时，线程还可能需要交换数据。此时要多看一步，哪些值能留在当前线程，哪些值要跨线程复用？ 语法 逻辑操作 硬件上可能发生什么 tl.sum(x, axis=0) tl.max(x, axis=0) 沿指定轴归约当前 program 的数据。 线程内先计算部分结果，warp 内可用 shuffle 交换，跨 warp 时可能使用共享内存。跨 program 的结果仍需另行合并。 rows[:, None] cols[None, :] 插入长度为 1 的轴，按广播规则构造二维地址。 表达式描述逻辑形状，通常无需把一份展开后的索引矩阵写到显存。 tl.zeros(shape, tl.float32) 构造初值为 0 的逻辑张量。 累加值通常分布在多个线程的寄存器中。不能据此推算分配了同等大小的共享内存。 tl.dot(a, b, acc) 做矩阵乘加并返回累加结果。 输入类型、形状、精度和 GPU 架构合适时可使用 Tensor Core。数据搬运可能借助共享内存。 tl.range(..., num_stages=s) 让编译器尝试对循环进行软件流水化。 下一轮的加载可能和本轮计算重叠。更多在途数据也可能占用更多寄存器或共享内存。 更完整的语法见 Triton Language API 。循环上的 tl.range 和启动时的 num_stages 作用范围有区别，后者主要针对为矩阵乘法供数的加载。 案例 用一个 kernel 计算 y = 2x + 1 现在把上面的语法放进同一个算子。输入是一维连续的 FP32 张量，长度固定为 2500， x[i] = i 。希望读入每个元素后在 GPU 上乘二加一，最后只写一次结果。先尝试每个 program 处理 1024 个位置，用 4 个 warp 协作。 运行环境 以下示例使用 Linux、NVIDIA GPU、CUDA 版 PyTorch 和兼容的 Triton。先在终端确认环境，最后一项应为 True 。缺少 Triton 时可查阅 安装说明 。 nvidia-smi python -m pip show torch triton python -c \"import torch; print(torch.__version__, torch.cuda.is_available())\" 完整代码 保存为 affine.py ，执行 python affine.py 。先从下往上读启动参数，再回到函数体看一次 program 做的事。 import torch import triton import triton.language as tl @triton.jit def affine_kernel(X, Y, n, BLOCK: tl.constexpr): pid = tl.program_id(axis=0) offs = pid * BLOCK + tl.arange(0, BLOCK) valid = offs \u003c n x = tl.load(X + offs, mask=valid, other=0.0) y = 2.0 * x + 1.0 tl.store(Y + offs, y, mask=valid) def affine(x, block=1024, warps=4): assert x.is_cuda and x.dtype == torch.float32 assert x.ndim == 1 and x.is_contiguous() n = x.numel() y = torch.empty_like(x) if n == 0: return y grid = (triton.cdiv(n, block),) with torch.cuda.device(x.device): affine_kernel[grid](x, y, n, BLOCK=block, num_warps=warps) return y if __name__ == \"__main__\": x = torch.arange(2500, device=\"cuda\", dtype=torch.float32) y = affine(x, block=1024, warps=4) torch.testing.assert_close(y, 2 * x + 1) print(y[-4:].tolist()) 预期最后四个输出为 [4993.0, 4995.0, 4997.0, 4999.0] 。输入张量和输出张量都在 GPU 上。Python 先用 torch.empty_like 分配输出空间，kernel 拿到的是地址， tl.store 才把结果写进这块空间。 逐行看一个 program 如何执行 先选最后一个 program。蓝色表示有效范围，斜线表示被 mask 屏蔽的位置。改变块长时，观察 grid 怎么变。保持块长不动，再改变 warp 数，观察线程数和元素范围。 BLOCK 256 512 1024 num_warps 2 4 8 每块线程数 完整块平均元素数 / 线程 选中块有效元素 完整块展示起始 8 个位置，尾块展示边界两侧各 4 个位置。蓝色列是读取值，绿色列是写回值。表格按逻辑下标排列，不代表某个 warp 的物理线程布局。 默认 grid 为 (3,)，每块 128 个线程，尾块写入 452 个元素。开启 JavaScript 可切换参数。 ① 启动与调度 triton.cdiv(2500, 1024) 向上取整得到 3，因而 grid=(3,) 。三个 program 的编号分别为 0、1、2。默认配置下，每块 4 × 32 = 128 个线程。一个完整块平均每个线程承担 8 个元素。这个平均数只能描述工作量，不能据此认定某条线程恰好处理连续的 8 个位置。 ② 算出地址和掩码 最后一块取到 pid=2 ，起点为 2 × 1024 = 2048。 tl.arange 生成块内下标 0 到 1023，两者相加得到 2048 到 3071。比较 offs \u003c 2500 后，前 452 个位置有效，后 572 个跳过。这个掩码描述的是逻辑元素，不能把 572 理解成停掉的线程数。 ③ 跟着下标 2499 看一次读写 X + 2499 相对首地址偏移了 2499 × 4 = 9996 字节。假设对应数据在 L1 未命中、在 L2 命中，这次读取就能从 L2 取得数据，无需再向显存请求它。实际执行中，硬件会合并同一 warp 的访问，单个元素的 4 B 只是逻辑大小。 得到的值是 2499。线程可以在寄存器中使用这个值，计算出 4999，再把它写到 Y + 2499 。乘法的中间结果没有单独分配全局张量，编译器还可能把乘和加合成一条乘加指令。最终指令与寄存器数要看编译结果。 紧接着的下标 2500 已越界。 tl.load 用 other=0.0 占位，按表达式求值会得到 1，但 tl.store 的掩码为假，因此不会写出这个 1。只保护读取、忘记保护写回，仍然可能越界。 改一个参数，再预测结果 只把 BLOCK 从 1024 改为 512，grid 从 3 块变成 5 块，每块仍有 128 个线程。接着把 num_warps 从 4 改为 8，grid 仍是 5 块，每块变成 256 个线程。两次调整都应得到相同的 2500 个输出。 怎样核实寄存器用量和缓存命中？ 这段代码能直接算出每块的线程数，以及整个 kernel 的有效数据量。输入读 2500 × 4 B，输出写同样多，合计 20000 B。这个数与性能分析器记录的 DRAM 流量可以不同，原因包括缓存命中、内存访问粒度和写回时机。 如果环境已安装 NVIDIA Nsight Compute 并允许采集性能计数器，可以对刚才的脚本执行下面的命令。过滤器只看 affine_kernel ，避免把用于校验的 PyTorch 运算算进去。 ncu --kernel-name regex:affine_kernel --section LaunchStats \\ --section Occupancy --section MemoryWorkloadAnalysis_Tables \\ python affine.py 要验证的问题 查看报告位置 如何读结果 启动参数生效了吗？ Launch Statistics 默认 Grid Size 为 3，Block Size 为 128。后者是线程数，和源码中的 BLOCK=1024 单位不同。 是否用了很多寄存器？ Registers Per Thread 和 Occupancy 比较不同配置下每线程寄存器数及限制驻留块数的因素，同时查看共享内存用量。仅凭占用率高低无法判断耗时。 加载主要从哪一层得到数据？ Memory Workload Analysis 分开读 L1/TEX、L2 的命中率和 DRAM 读写字节。各层统计的请求集合不同，不能把两级命中率直接相加。 这个案例只有 3 个线程块，适合对照代码理解分工，测出的缓存比例容易波动。若要比较性能，保持算子不变，把输入放大，固定 GPU、形状和类型，预热后每次只改一个参数。更多指标见 Nsight Compute 指标说明 和 命令行手册 。 延伸阅读 合并访存 · 向量加法 · 矩阵乘法 · CUDA 编程模型",
  "alias": "AIInfra 推理 "
 },
 {
  "title": "LeetGPU Matrix Multiplication：用 Triton 实现分块矩阵乘法",
  "url": "/ai-infra/matrix-multiplication-triton.html",
  "date": "2026-12-29",
  "excerpt": "从 C[0,1] 的一次点积到 64 × 64 输出块，逐行查看 Triton 的二维指针、掩码和 FP32 累加器。切换评测尺寸和尾块示例，看懂 N 维补零与写回。",
  "category": "AI Infra",
  "tags": [
   "AI Infra",
   "Triton",
   "LeetGPU"
  ],
  "series": "Triton",
  "series_order": 4,
  "body": "LEETGPU 02 / MATRIX MULTIPLICATION 用 Triton 实现分块矩阵乘法 读入 A 的一行，能不能顺便算完 64 列？把输出切成 64 × 64 的小块，沿 N 维分轮累加，跟着一个 program 走完矩阵乘法。 2026-12-29 Triton 3.6.0 Tesla T4 查看原题 ↗ C = A × B 点击右侧矩阵的数查看计算过程 1 2 3 4 × 5 6 7 8 = 19 22 43 50 C[0,1] = 1 × 6 + 2 × 8 = 22 本篇目录 01 矩阵点积 02 分块策略 03 逐行讲解 04 地址计算 05 边界处理 06 数据复用 07 实测与调优 ↑ 回到顶部 01 从一个输出元素开始 LeetGPU 原题 给出三个按行连续存储的 float32 矩阵，各维范围为 1 到 8192。保留 solve(a, b, c, M, N, K) 的签名，直接写入传进来的 C。不能用外部矩阵乘法库。 A [M, N] × B [N, K] → C [M, K] C[m,k] = Σ A[m,n] × B[n,k] (0 ≤ n \u003c N) 注意累加维度。 Triton 教程 里沿 K 累加。这道题里两个输入共享的是 N 。所以 grid 看 M 和 K，循环次数看 N。 02 一个 program 算哪一块 评测使用 M=8192, N=6144, K=4096 。沿输出的行、列方向分别以 64 为块长切分，就得到 grid=(128, 64) ，共 8192 个 program。看其中的 (pm, pk) = (1, 0) ，它从头到尾只负责 C 的第 64～127 行、第 0～63 列。 轮次 t A 取哪些列 B 取哪些行 该块已累加的项数 / 元素 0 0～31 0～31 32 1 32～63 32～63 64 191 6112～6143 6112～6143 6144 每一轮 [64,32] × [32,64] 都得到 [64,64] 。累加器在循环外清零，循环内更新 192 次，退出循环才写回。不同 program 写入的区域互不重叠，无需原子加。 03 逐行看分块和累加 拖动滑块，观察 A 的蓝色块 向右移动、 B 的橙色块 向下移动。 C 的绿色块 始终停在同一位置，累加每一轮的结果。切到「尾块示例」后，选「块内比例」看哪些位置被屏蔽，再点第 18、19、22 行核对掩码和部分和。 solution.py 逐行讲解 完整源码 复制代码 评测尺寸 尾块示例 输出块 整体位置 块内比例 首轮 ‹ › 末轮 t ← 上一行 下一行 → 完整源码 import torch import triton import triton.language as tl @triton.jit def matmul(a, b, c, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr): pm = tl.program_id(0) pk = tl.program_id(1) m = pm * BM + tl.arange(0, BM) k = pk * BK + tl.arange(0, BK) acc = tl.zeros((BM, BK), tl.float32) for t in range(tl.cdiv(N, BN)): n = t * BN + tl.arange(0, BN) pa = a + m[:, None] * N + n[None, :] pb = b + n[:, None] * K + k[None, :] ma = (m[:, None] \u003c M) & (n[None, :] \u003c N) mb = (n[:, None] \u003c N) & (k[None, :] \u003c K) x = tl.load(pa, mask=ma, other=0.0) y = tl.load(pb, mask=mb, other=0.0) acc = tl.dot(x, y, acc, input_precision=\"ieee\") pc = c + m[:, None] * K + k[None, :] mc = (m[:, None] \u003c M) & (k[None, :] \u003c K) tl.store(pc, acc, mask=mc) def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, M: int, N: int, K: int): BM, BN, BK = 64, 32, 64 grid = (triton.cdiv(M, BM), triton.cdiv(K, BK)) matmul[grid](a, b, c, M, N, K, BM, BN, BK, num_warps=4, num_stages=2) 04 二维下标如何变成显存地址 行优先存储时，向下走一行要跨过整行的元素。A 每行有 N 个元素，B 和 C 每行都有 K 个元素。指针加法的单位是元素， 不用再乘 4 。 pa = a + m[:, None] * N + n[None, :] pb = b + n[:, None] * K + k[None, :] pc = c + m[:, None] * K + k[None, :] 只看 pa 左上角的 2 × 3 个位置。设 N=35、m=[64,65]、n=[32,33,34]。 [:, None] 把行号排成一列， [None, :] 把列号排成一行，两边相加时广播。 [ 64 ] × 35 + [ 32 33 34 ] = [ 2272 2273 2274 ] [ 65 ] [ 2307 2308 2309 ] [2,1] [1,3] [2,3] 同一行向右走 1，同一列向下走 35。这个结果还是相对 a 的偏移，直到 tl.load 才读到矩阵里的浮点数。B 换成 n × K + k ，所以新一轮 n 增加 32 时，A 向右移 32 个元素，B 向下移 32 行。 回到第 16 行，查看尾块的地址偏移 ↑ 05 输入补零，输出只加掩码 评测尺寸恰好整除分块，容易掩盖错误。改用 [67,35] × [35,70] ，盯住右下角的 program (1,1)。它只有 3 行、6 列需要写，最后一轮 n 也只剩 32、33、34 三个有效下标。 位置 有效区域 越界时怎么办 读 A 3 × 3 = 9 ma 为假，x 对应位置补 0 读 B 3 × 6 = 18 mb 为假，y 对应位置补 0 写 C 3 × 6 = 18 mc 为假，跳过写入 令 A、B 的有效元素全为 1，跟踪 C[64,64] 。首轮得到 32，末轮增加 3，最后写入 35。若只给 store 加掩码，读入时就可能越界。若 load 用了掩码却省略 other=0.0 ，无效项的值未定义，仍可能污染有效输出的点积。 回到第 22 行，观察最后 3 项如何累加 ↑ 06 数据存在哪里，分块省了什么 Python 在 CPU 上算 grid 并启动 kernel。A、B、C 的数据在 GPU 显存中，T4 用的是 GDDR6。加载时可能命中缓存，编译器也可能安排共享内存暂存。 acc 通常分布在各线程的寄存器里，最终由 tl.store 写回 C。 一个完整轮次加载 2 × 64 × 32 个 float，共 16 KiB 。x 中的一个值可以用于 64 列，y 中的一个值可以用于 64 行。按乘、加各计一次，完成 2 × 64 × 64 × 32 = 262,144 次浮点运算。只算这轮的输入，平均每字节对应 16 次运算。这个比值没计入最终写回，也没有测量实际显存流量。 把输出块放大能提高复用，同时也增加累加器的负担。这里 4 个 warp 共 128 个线程，4096 个结果平均每线程 32 个 float。地址、临时值也要占空间，因此实际寄存器用量要看编译结果。 07 T4 实测与调优 LeetGPU 提交通过 · 121.69 ms 2026-12-29，NVIDIA Tesla T4，Triton 3.6.0。上面的代码使用 64 × 32 × 64 分块，4 个 warp，2 个流水线阶段。 按题面评测尺寸估算，2 × 8192 × 6144 × 4096 ≈ 4123 亿次浮点运算。除以本次提交用时 0.12169 秒，得到约 3.39 TFLOP/s 。这是一次提交的有效吞吐量，便于以后换分块大小时比较。 我还用 NumPy 在 CPU 上模拟相同的索引、掩码和分块累加，对照双精度矩阵乘法检查了 10 组输入。包括题目的两个样例、三维同时不整除的 (67,35,70) 和需要 192 轮的 (128,6144,64) 。这些测试用来排查下标和边界错误，GPU 耗时单独看平台评测。 精度上选用 tl.dot(..., input_precision=\"ieee\") ，保留 FP32 输入精度，避免在支持 TF32 的设备上自动降低输入精度。浮点加法的顺序仍可能带来末位差异。 下一步可以固定 BN=32，对比 64 × 64 和 128 × 64 两种输出块，先确认结果一致，再比较多次运行的中位耗时。若想复用 B，还可以试着让同一列上相邻的输出块靠近调度，观察 L2 命中率。 延伸阅读 GPU 硬件基础 Triton 语法与硬件 tl.dot ↗ tl.load ↗ tl.store ↗ LEETGPU / 01 ← 上一篇 · 向量加法 回到顶部 ↑",
  "alias": "AIInfra 推理 "
 },
 {
  "title": "LeetGPU Vector Addition：用 Triton 实现向量加法",
  "url": "/ai-infra/vector-addition-triton.html",
  "date": "2026-12-28",
  "excerpt": "切换首块与尾块，跟踪 1024 个下标的取值、掩码和读写。对照 CUDA float4，计算 T4 上的有效带宽。",
  "category": "AI Infra",
  "tags": [
   "AI Infra",
   "Triton",
   "LeetGPU"
  ],
  "series": "Triton",
  "series_order": 3,
  "body": "LEETGPU 01 / VECTOR ADDITION 用 Triton 实现向量加法 2500 万个元素，每块处理 1024 个。最后一块只剩 64 个有效位置，另外 960 个位置怎么处理？从一行加法看懂 Triton 的下标和掩码。 2026-12-28 Triton 3.6.0 Tesla T4 查看原题 ↗ C[i] = A[i] + B[i] 点击最后一行的数查看计算过程 A 1 2 3 4 5 B 5 4 7 8 2 C 6 6 10 12 7 C[2] = 3 + 7 = 10 本篇目录 01 下标分配 02 逐行讲解 03 尾块掩码 04 对齐提示 05 CUDA 对照 06 带宽与成绩 ↑ 回到顶部 01 一个 program 负责哪段下标 输入是两个长度为 N 的 float32 向量，计算 C[i] = A[i] + B[i] 。平台已经分配好 GPU 张量，保留 solve(a, b, c, N) 的函数签名，把结果写入 c。N 的范围为 1 到 10⁸，题目要求使用原生算子。 我把向量切成每块 1024 个元素。 tl.program_id(0) 选出一块， tl.arange(0, 1024) 给出块内的 1024 个偏移。两者组合，就能一次算出这一块的全局下标。 offs = pid * 1024 + tl.arange(0, 1024) grid = (triton.cdiv(25_000_000, 1024),) # (24415,) pid 起始下标 块内最后一个下标 有效元素 0 0 1,023 1,024 1 1,024 2,047 1,024 24,414 24,999,936 25,000,959 64 02 逐行看下标、掩码和读写 先看尾块的第 12 行。绿色表示有效位置，斜纹表示被屏蔽的位置。切换到 pid = 0，观察同一行的变化，再点第 13～15 行，跟踪一次完整读写。 solution.py 逐行讲解 完整源码 复制代码 选择 program pid = 0 pid = 1 尾块 · 24414 N = 25,000,000 B = 1024 每段 64 个位置 ← 上一行 下一行 → 完整源码 import torch import triton import triton.language as tl @triton.jit def vector_add_kernel(a, b, c, n_elements, BLOCK_SIZE: tl.constexpr): pid = tl.program_id(axis=0) offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE) # 提示编译器：offs 连续且按 BLOCK_SIZE 对齐，利于生成 128-bit 向量化访存 offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK_SIZE), BLOCK_SIZE) mask = offs \u003c n_elements x = tl.load(a + offs, mask=mask) y = tl.load(b + offs, mask=mask) tl.store(c + offs, x + y, mask=mask) # a, b, c are tensors on the GPU def solve(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, N: int): BLOCK_SIZE = 1024 grid = (triton.cdiv(N, BLOCK_SIZE),) vector_add_kernel[grid](a, b, c, N, BLOCK_SIZE=BLOCK_SIZE, num_warps=4) 03 最后 960 个位置怎么办 25,000,000 = 24,414 × 1024 + 64。最后一块从 24,999,936 开始，到 24,999,999 就读完了。下标向量仍有 1024 项， offs \u003c n_elements 让前 64 项为 True，其余 960 项为 False。 mask = offs \u003c n_elements x = tl.load(a + offs, mask=mask) y = tl.load(b + offs, mask=mask) tl.store(c + offs, x + y, mask=mask) 为什么没填 0 也能算对？ 这里的加法只依赖同一位置的 x 和 y。无效位置的值虽然未定义，但写回时也被同一组 mask 屏蔽。换成矩阵乘法，多个位置要加进同一个和里，尾部就需要显式补零。 回到第 15 行，查看尾块写回范围 ↑ 04 对齐提示会改变 offs 吗 对照第 9 行和第 11 行， 下标、形状、类型都相同 。它们描述的是编译器可以利用的两条信息。 提示 在这里为什么成立 tl.multiple_of 这一组的起点是 pid × 1024，能被 1024 整除。 tl.max_contiguous 块内下标步长为 1，从起点开始连续 1024 项。 把起点改成 pid * 1000 ，在 pid = 1 时起点就是 1000，原来的对齐提示不再成立。编译器可能信任这些信息，改下标时也要重新检查提示。 这段代码每个 program 用 4 个 warp，共 128 个线程。完整块平均每线程处理 8 个 float。能否把每 4 个 float 合成一次宽访存，还要看基址对齐、掩码和编译器布局。可以在 Assembly 里找 ld.global.v4.f32 等宽加载指令，或者去掉提示后比较两次编译结果。 回到第 11 行，对照提示前后的下标 ↑ 05 和手写 CUDA 对照 在 CUDA 中，一个线程可以用 float4 搬运四个连续的 float，剩余不足四个的部分单独处理。下面的写法假设三个向量的首地址都按 16 字节对齐，输入和输出缓冲区独立。 任务 CUDA Triton 定位 blockIdx、threadIdx 和步长 pid 和块内偏移 向量化 显式使用 float4 编译器根据布局和对齐选择 边界 单独处理 N % 4 加载、写回共用 mask 查看 CUDA float4 参考实现 __global__ void vector_add ( const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C, int N) { const int tid = blockIdx.x * blockDim.x + threadIdx.x; const int stride = gridDim.x * blockDim.x; const int n4 = N >> 2; const float4* A4 = reinterpret_cast \u003c const float4*>(A); const float4* B4 = reinterpret_cast \u003c const float4*>(B); float4* C4 = reinterpret_cast \u003cfloat4*>(C); for ( int i = tid; i \u003c n4; i += stride) { float4 a = A4[i], b = B4[i], c; c.x = a.x + b.x; c.y = a.y + b.y; c.z = a.z + b.z; c.w = a.w + b.w; C4[i] = c; } for ( int i = (n4 \u003c\u003c 2) + tid; i \u003c N; i += stride) { C[i] = A[i] + B[i]; // 尾部 N % 4 个元素标量处理 } } 06 用有效带宽比较成绩 每个输出只做一次加法，却要读 A、读 B、写 C。按每个 float 占 4 字节计算，2500 万个元素至少要搬运 300 MB 的逻辑数据。用 T4 标称的 320 GB/s 估算，理想用时约 0.94 ms。 下面是 2026 年 12 月 28 日记录的 T4 · Triton 排行榜前三名。有效带宽按 300 MB 除以运行时间折算。 名次 用户 Runtime 折算带宽 1 ElectricOracle266 1.1820 ms ≈ 254 GB/s 2 will 1.1860 ms ≈ 253 GB/s 3 MagneticInventor149 1.1888 ms ≈ 252 GB/s 榜首 1.1820 ms 对应约 254 GB/s，约为标称带宽的 79%。调参时，可以先固定 4 个 warp，对比 1024、2048 和 4096 三种块大小，再固定块大小比较 4 和 8 个 warp。每组多跑几次、取中位数，才能区分稳定收益和测量波动。 延伸阅读 GPU 硬件基础 Triton 语法与硬件 T4 排行榜 ↗ tl.load ↗ tl.store ↗ LEETGPU / 02 下一篇 · 矩阵乘法 → 回到顶部 ↑",
  "alias": "AIInfra 推理 "
 },
 {
  "title": "从 MoE 到 EPLB，再到 DeepInfer：一条主线看懂大模型推理优化",
  "url": "/ai-infra/moe-ep-eplb-deepinfer.html",
  "date": "2026-12-18",
  "excerpt": "专家分卡后，热门专家会拖慢整个批次。结合路由、权重搬运和负载分布图，分析 EPLB 的调度取舍。",
  "category": "AI Infra",
  "tags": [
   "AI Infra",
   "MoE",
   "EPLB",
   "DeepInfer"
  ],
  "series": "MoE",
  "body": "0. 推理框架在解决什么问题？ 模型定义了能力的上限，而 把能力以合理成本卖给海量用户 ，是推理框架要解的题。 DeepSeek 在开源 DeepInfer 时给出了两组官方数字：单个集群每天服务 155 万亿 token ；按低谷时段定价折算，每加速卡小时收入约 $17.6（Ascend 950DT）/ $47.5（NVIDIA SM100） 。推理是一门按卡时计费的生意，吞吐每提一个百分点都是真金白银。支撑这些数字的，是一条环环相扣的优化链。从底算子，到推理框架，集群调度都是分析问题不同的考虑角度，本文主要从框架角度来考虑eplb这个特性的重要意义，为了铺垫，我们先从 Transformer 的两个重要模块说起。 1. Transformer 常见模块 主流 Transformer 中每一层有两个重要模块： Attention ：让每个 token 去看上下文序列中的其他token进行耦合计算。它的计算复杂度一般随着序列长度呈平方级增长，一些诸如稀疏注意力、线性注意力，滑动窗口注意力对这块计算做了一些优化，可以降低整体的计算复杂度。 FFN： 每个token原地计算。一般是先升维、经过激活函数、然后再降维。它每 token 的计算量与序列长度无关；FFN又分为dense和MoE（Mixture of Experts）两类架构。 Transformer vs MoE：左侧为稠密 decoder block（含标准 FFN），右侧为 MoE decoder block（Router + Top-K 专家）（图源：Daily Dose of Data Science） MoE 可以理解为多个 dense FFN 的并联，每个小 FFN 叫一个 专家（Expert） ，通过 Router（门控） 决定每个 token 路由到哪些专家上进行计算——只有被选中的少数专家参与这个 token 的计算。这样有很大的好处： 总参数可以沿 scaling law 继续涨（更大容量、更多知识），而每 token 只激活 Top-K 个专家，推理计算量不随总参数线性增长 。在保持scaling law提升的同时，保证模型推理性能不会随着线性增长，目前moe对于大模型的架构设计而言已经是标配了，看一个真实模型：DeepSeek-V3 的 MoE 层里，每个 token 的 FFN 输出由两部分组成： 路由专家分支 ——门控 router 为每个 token 从 256 个路由专家中选 8 个，被选中的专家各自计算后按路由得分加权求和； 共享专家分支 ——每个 token 都必须经过的共享专家，不经过路由。两部分相加得到最终 MoE 层输出。 DeepSeek-V3 架构：MLA 注意力与含共享专家、路由专家的 DeepSeekMoE 前馈层（图源：DeepSeek-V3 Technical Report 图 2 · 中文解读配图） 那么专家权重是怎么分布到卡上的？是不是每张卡都存全部专家？ 2. EP：专家太多一张卡放不下？那就分卡存放 2.1 从单卡到多卡：Expert Parallelism 单卡 MoE 有两个天花板：显存装不下全部专家权重；batch 不够大时矩阵乘法「吃不饱」。 专家并行（EP） 的思路很直白：把不同专家放到不同卡上。每张卡只驻留一部分专家，但服务 所有 token 中路由到专家的那部分。这样： 每卡权重变小，省下的显存可以放更多 KV cache、撑更大 batch； 每张卡上的专家矩阵乘法面对的是「全局 batch 里属于我的任务」，计算密度更高。 代价是： token 得跨卡旅行 。路由结果出来后，token 要被送到持有目标专家的卡上算完，再送回。这就是 EP 前向的两段通信： Dispatch（分发） ：通过卡间通信，把每个 token 发到它选中的专家所在的 rank； Combine（回传） ：专家算完后，再一次卡间通信把结果送回源 rank，按路由权重加权合并。 一个 MoE 层的前向，naive 做法是把每件事拆成独立步骤串行执行：先跑 router 算出每个 token 该去哪个专家，再通过 dispatch 把 token 发到对应卡的专家上，然后在每张卡上跑专家的前馈——升维矩阵乘（GEMM1，也叫 gate_up）、过激活函数（SwiGLU）、降维矩阵乘（GEMM2，也叫 down），最后通过 combine 把结果送回源卡并按路由权重加权合并。算下来一个层至少 6 个独立步骤，每一步都有 kernel 启动和通信建链开销，步骤之间还要等数据到位，通算无法重叠。 昇腾上的优化思路是把这些步骤逐步「焊」在一起，砍掉中间环节，让通信和计算重叠起来。按融合深度递进： all-gather / all-to-all ：解决 dispatch 和 combine 的基本通信。EP size 小于 Top-K 时用 all-gather 就够——每张卡需要收的 token 来源少，一把全收；大 EP 场景下 token 散落在很多卡上，all-to-all 点对点交换更高效。 MC2 ：把 router 的路由逻辑塞进 dispatch 通信算子内部——不再「先算路由、再发数据」，而是边算路由边发；combine 端同理，把加权合并融进通信收尾。通信和路由计算从此重叠。 Fused-MC2 ：更进一步，把中间的专家前馈计算（GEMM1 → SwiGLU → GEMM2）也搬进通信窗口——一张卡还在往别的卡发数据，另一张卡收到后已经可以开始算了，通算深度重叠。 Mega MoE ：在 Fused-MC2 基础上再并入共享专家计算、FP8 量化和 TopK 选路等周边算子，把一个 MoE 层几乎压成一个融合大 kernel。 1797315915569 上图把五种后端的一个 MoE 层拆成了「阶段条」：绿色是独立通信算子，紫色是独立计算算子，蓝色是 CANN 融合通信算子（通信里顺带做路由或加权），橙红色是通算全融合 kernel。从上往下，阶段数从 AllGather 的 7 段、All2All 的 9 段，压到 MC2 的 5 段，最后 FusedMC2 和 MegaMoE 各只剩 1 段。不过阶段数不是唯一标尺：All2All 阶段最多，但每次通信只传需要的 token；AllGather 阶段居中，但每次都是全量 token。真正的收益来自两头——减少 kernel 启动和中间落盘，以及让通信与计算叠在一起。 下面这幅图进一步画出每种后端下 token 在 rank 之间的具体流转。设 4 个 rank 各持一个专家（R0–R3 对应 E0–E3），初始时 R0 有 token A、R1 有 B、R2 有 C、R3 有 D： 1797315902233 AllGather：全员拿全量 。先把 A、B、C、D 全量聚合，每个 rank 都拿到全部 4 个 token，各自用本地专家把它们算一遍（R0 用 E0 算 A/B/C/D），最后把结果送回 token 的源 rank 做归约。好处是完全不用路由排序，坏处是通信量随 rank 数膨胀，所以只适合 EP size 小于 Top-K 的小规模场景。 All2All：只传需要的 。R0 的 token A 路由到 E0 和 E3，E3 在 R3 上，于是 R0 只把 A 发给 R3，同时自己留下 A 算 E0；R0 收到的则是其他 rank 发来的、目的地是 E0 的 token。通信量正比于实际路由的 token 数，但为此要先 permute（按目的地重排）再点对点交换，算完还要 unpermute、第二次 all-to-all 把结果送回源 rank、再合并，所以阶段数反而最多（9 段）。 MC2：路由焊进通信 。把「路由排序 + 通信」焊成一个 CANN dispatch 算子，「通信 + 加权合并」焊成一个 combine 算子，permute/unpermute 这些中间环节直接消失，阶段从 9 压到 5。dispatch 结束时 R0 手里就是「目的地为 E0 的 token」——路由已经在通信里顺手做完了。 FusedMC2：一个 kernel 全包 。dispatch、GEMM1、Act、GEMM2、combine 全部塞进同一个 kernel，中间结果不落 HBM，通信和计算在 kernel 内部流水线式重叠。 MegaMoE：连共享专家也进来 。在 FusedMC2 基础上把 shared expert、量化、topk 加权一并并入，共享专家在同一个 kernel 里算完，上层不用再为它单独发起一轮计算。 从 AllGather 到 MegaMoE，本质是在「通信量」和「融合度」之间找平衡：AllGather 用全量通信换零路由开销，All2All 用精确交换把通信量降下来，MC2 之后则是在精确交换的基础上不断砍掉中间环节。 3. EPLB：热门专家忙碌，冷门专家空闲，怎么办？ 3.1 问题：负载天生不均衡 Router 的选择由数据分布决定，不同的数据分布对于不同的专家有着独特的偏好分布，看图中第二块（Aux-Loss-Free，Layer 9）的第 25 列：同一位专家在数学文本这一行明显更深，在英文维基和 GitHub 两行较浅。色标上的 1 表示理想均分，4 表示这位专家承担了理想值的四倍。这是技术报告对两个 16B 实验模型 在 Pile 测试集上的观测。 16B 对照实验热力图：第 9、18 层在 Wikipedia、GitHub、DM Mathematics 上的专家相对负载（图源：DeepSeek-V3 Technical Report 图 9 · 中文解读配图） 而 MoE 这里存在着明显的木桶效应，每一步的耗时由最慢的那张卡决定 。一张卡上的热门专家排长队，其他卡算完了也只能干等，这是 EPLB（Expert Parallelism Load Balancer）要解的题。 3.2 思路：给热门专家开分身，再定期重新排布 EPLB 的核心机制两句话： 冗余专家（redundant experts） ：在 num_logical_experts 之外，额外分配 num_redundant_experts 个物理槽位，用于托管热门专家的副本。路由时同一个逻辑专家可以被多个物理槽位接收，命中按副本数分流。 周期性重排 ：每 N 步统计各专家的负载热度（ expert_load_window ），用重排策略（默认策略或风险感知的 STAIR 策略）计算新的 physical_to_logical_map ，决定哪些专家放在哪张卡、哪些专家需要副本。 EPLB 重排与布局对比：收集负载 → 决定副本数 → 均匀放置 + 两卡三槽三种布局的峰均比变化 峰均比 = 最忙卡命中数 ÷ 每卡平均命中数 ，越接近 1 越均衡——这正是代码中 PlacementImbalance.mean_ratio 的定义。注意布局 2：只给 A 开副本，A 的 50 次命中被分流，B 的 50 次仍全在卡 0；布局 3 给 A、B 都开副本并分到不同卡，两卡才各算 50 次。 瓶颈往往不是「一个专家太热」，而是「两个热门专家挤在同一张卡」 ——STAIR 策略正是根据历史命中和风险预估（ expert_risk = mean + z_score * sqrt(variance) ），决定下一轮把谁放在一起、给谁留副本。 这里还有一个容易被忽略的成本： 副本不是白来的，每开一个副本就多占一个物理槽位（显存） 。上图里 6 个物理槽位中有 2 个是冗余槽位，就是为副本预留的预算；布局 1 里这两个槽位被冷门专家 C、D 的副本占着，等于白付了两份显存却没换来均衡。所以 num_redundant_experts 是在「均衡收益」和「显存开销」之间做权衡，并不是越多越好。 顺带说清搬运量：上图从布局 1 到布局 3，真正需要跨卡复制的只有 A、B 两份权重（都从 Rank 0 到 Rank 1）；Rank 0 上的 B 槽位改标为 B'、Rank 1 上的 D' 改标为 D，权重完全相同，只需改映射、不用搬数据。所以副本的搬运成本取决于副本离原专家有多远，这也是放置策略要考虑迁移约束的原因。 STAIR 是怎么算的？ 一句话：不按平均负载排序，而按「风险分」排序—— risk = mean + z·√variance ，方差大（爱突发）的专家分数更高，优先给它们开副本，防的是下一步的峰值而不是上一步的均值。重排前有滞回门控：只有均衡度相对上次提交恶化超过 5%、或绝对均衡度低于 0.90 的层才进入重排，避免小波动引发反复搬运；重排后还有验收：预测的 mean 和 p95 峰均比都优于当前布局才接受，否则维持现状。 STAIR 风险打分示意：X 均值低但波动大（风险 70），Y 均值高但平稳（风险 63），副本优先给 X 3.3 异步搬运：重排不能打断推理 重排的难点在于：搬专家权重时，推理不能停。vllm-ascend 的异步 EPLB 把这件事做成了一个 后台准备 + 前台提交 的双线程协议： 后台线程 （async worker）负责「搬运准备」： 收集负载 ：跨 EP rank 做 all_reduce 汇总各专家命中次数（ expert_load_window ） 规划新布局 ：调用 policy.rebalance_experts() 计算新的 physical_to_logical_map ，输出 PlacementPlan （每张卡放哪些专家、每个专家从哪个卡的哪个槽位搬来） D2D 权重搬运 ：按 source_rank_ids 和 source_slot_ids ，通过 HIXL READ（或 Gloo P2P 回退）把专家权重从源卡读到目标卡的工作区缓冲 发布待提交结果 （ pending_result ）：搬运完成后，后台线程把新布局和权重缓冲打包，等前台来取 前台线程 （decode forward）负责「安全提交」： decode 前向 ：正常用旧布局跑 batch 检查 pending ：在两次 decode 步之间的安全边界，检查 pending_result 是否就绪（跨 rank 做 all_reduce 确认所有 rank 都准备好了） 提交新布局 ：安装权重、更新 logical_to_physical_map 、调用 refresh_expert_replica_routing_table() 刷新路由表 回 consumed ：通过 consumed_event.record() 通知后台线程工作区可以复用 异步 EPLB 协议与单槽位三时刻：后台准备 D2D 搬运与前台 decode 交叠 + 旧布局 → 复制到工作区 → 提交新布局 为什么这么讲究？因为 不同 rank 若用不同布局计算同一轮任务，路由就会把 token 发到错误的专家上 ——正确性事故。所以「异步」指的是准备工作与推理交叠，而不是各卡可以各自为政。提交是逐层的：第 1 层可能已用新布局，第 2 层仍按旧表接请求；但同一层内，所有 rank 必须同一轮切换。 小结一下这条因果链：MoE 让计算稀疏 → EP 用通信换 batch 和显存 → 负载偏斜让 EP 出现短板 → EPLB 用冗余副本 + 周期重排把短板补齐 → 异步搬运让重排开销不阻塞推理。 每一环都是上一环的代价催生的。 3.4 实际案例：D2D 传输计时指标与调优 每次重平衡周期提交后，日志会输出两行： (Worker_DP0_TP0_EP0 pid=4670) INFO 12-12 01:57:22 [patch_eplb.py:900] HIXL EPLB transfer: model=... rank=0 launch_ms=1983.452 background_transfer_ms=113.086 confirmation_ms=96.335 foreground_wait_ms=3.673 requests=198 bytes=16101556224 layers=40 migration_span_steps=478 migration_deferred_steps=438 (Worker_DP0_TP0_EP0 pid=4670) INFO 12-12 01:57:22 [patch_eplb.py:722] Ascend async EPLB cycle committed: model=... mean=10.5441->2.2501 p95=13.3556->3.4995 changed_layers=40 rank_transfers=15106 cross_node_transfers=0 理解这些日志对于应用eplb，调优eplb具有关键意义 第一行是传输计时，第二行是重排效果。逐字段解释： 日志字段 含义 launch_ms CPU 侧发起 HIXL READ 请求的耗时。上例 1983 ms background_transfer_ms HIXL 链路上实际数据传输的时间。113 ms 传完 16.1 GB，有效带宽约 142 GB/s。 confirmation_ms 轮询确认所有传输完成的时间。 foreground_wait_ms decode 前向被阻塞等待搬运完成的时间。理想值接近 0；上例 3.673 ms。 requests HIXL 传输请求总数。198 / 40 层 ≈ 5 请求/层。 bytes 传输总字节数。约 16.1 GB，对应 40 层全部路由专家权重。 migration_span_steps 从触发重排到提交成功，前台总共走的 decode 步数。 上例 478 步。 migration_deferred_steps 前台发现搬运没完成而跳过提交的步数。 上例 438 步——478 步里 438 步在等。 mean / p95 重排前后的峰均比。上例 mean 从 10.54 降到 2.25，p95 从 13.36 降到 3.50。 rank_transfers 总共发生的 rank 间传输次数。 cross_node_transfers 跨节点传输次数。0 说明全是节点内搬运。 我们设置的 expert_rearrangement_step_interval 是两次重排之间的步数预算；这段时间里除了搬运，还要留出 window_size 步让统计窗口重新填满（否则下一轮决策用的还是旧布局时期的数据），所以真正留给专家搬运的是 interval - window_size ，而搬运实际消耗的步数是 migration_span_steps 。上例 438/478 ≈ 92% 的 migration_deferred_steps 占比，直接反映了异步重叠的质量。这 438 步前台并没有卡死：decode 照常在跑，只是每步检查 pending_result 时发现搬运还没完成，就继续用旧布局提交。真正耗时的是后台线程：STAIR 策略在 CPU 上用 numpy 做风险预估和放置规划（ plan_rebalance ），这一步计算量大，通常要数秒到十余秒；规划完成后才是 HIXL READ 的 D2D 传输（上例 launch_ms + background_transfer_ms + confirmation_ms ≈ 2.2 秒）。也就是说， migration_deferred_steps 绝大部分花在等后台策略计算完成，而不是等 D2D 传输 。这也解释了为什么 foreground_wait_ms 只有 3.673 ms——前台每步只是发一次 all_reduce 确认就绪状态，并不等搬运完成，真正阻塞的时间极短。 还有一层容易忽略的换算： step_interval 的单位是「步」，但真正的预算是墙钟时间。decode 每步每个序列只算一个 token，单步耗时比 prefill 短得多，同样一段墙钟时间换算成 decode 的步数会大得多，所以 decode 的 interval 通常要比 prefill 设得更大——DeepInfer 的 prefill 每 1,000 步重排、decode 每 10,000 步，除了搬运机制不同（见 4.1 节），也有这层「步数不能直接比较」的原因。反过来，把 prefill 的步数照搬给 decode，实际留给搬运的墙钟时间会被压缩一个数量级， migration_span_steps 很容易超过 interval。 这个 deferred 占比高的现象说明：interval 的设置很有学问——设太小，策略计算还没跑完就触发下一轮，多轮重排叠加；设太大，负载变化后要等很久才重排，均衡响应慢。经验式 step_interval ≈ window_size + 2 × MoE 层数 给的是起点值，上线后需要根据日志里 migration_span_steps 的实际值动态修正。最理想的场景是 step_interval = window_size + migration_span_steps 。 调优速查： migration_span_steps > expert_rearrangement_step_interval → 时间预算不足，调大 interval 或减少搬运量 migration_deferred_steps / migration_span_steps 比值高 → 大部分步骤在等搬运，异步重叠几乎失效 foreground_wait_ms 持续增长 → decode 已被阻塞，需立即增大 interval launch_ms >> background_transfer_ms → CPU 侧瓶颈，请求粒度太细 background_transfer_ms 大 → HIXL 带宽瓶颈，检查互联拓扑和内存对齐 cross_node_transfers > 0 → 有跨节点搬运（比节点内慢），检查放置策略是否优先节点内排布 4. DeepInfer 做了什么，我们能借鉴什么？ DeepInfer 是 DeepSeek 支撑 V4.1-Flash 大规模线上服务的推理框架，2026 年开源，脱胎于 vLLM，同时支持 NVIDIA SM100 和 Ascend 950 。它展示了一套 被 155 万亿 token/天验证过的系统级取舍 。开源仓库目前只包含离线推理引擎；PD 分离、KV 存储集群、全局负载均衡等组件与内部基础设施耦合，尚未开源。下面的借鉴点来自开源代码对比与官方 Q&A。 4.1 EPLB 参数与搬运机制对比 对于启动参数而言，DeepInfer 的 EPLB 参数配置（来自官方 Q&A）： 场景 每卡冗余专家 统计窗口 重排周期 官方实测 moe_lb Prefill 4 100 步 每 1,000 步 1.045–1.074 Decode 1（EP64 取整后约 7 专家/卡，不含共享专家） 1,000 步 每 10,000 步 1.090 这里面一个重要启法是： prefill 和 decode 的 EPLB 参数应该不同 （prefill 负载变化快、窗口短；decode 稳定、窗口长） 为什么 DeepInfer 的 decode 间隔高达 10,000 步，而昇腾上往往不会设置这么大？因为搬运机制根本不同。 DeepInfer 的搬运是 同步 的——搬运时 decode 必须停下来等，大间隔是为了把停顿摊薄到可忽略。而 vllm-ascend 在昇腾上的搬运是 异步 的——后台线程做 D2D 权重搬运（HIXL READ），前台 decode 照常跑旧布局，搬完后前台在安全边界提交新布局。 从工程角度优化来看的话，有以下5点是可以迁移过来的 1. 统计采集融合进 device graph DeepInfer 用一个 TileLang kernel（ update_eplb_step_tl ）完成「累计计数 → 写窗口 → 记录 token 总数 → 清零」四件事，decode 时随最后一个 MoE 层一起捕获进 device graph，零 CPU 开销。vllm-ascend 当前在 Python 层逐层 record_load ，不在 graph 内。借鉴方向：把统计采集做成融合 kernel，进 graph 捕获。 2. 负载规划在 NPU 上用 TileLang kernel 跑 DeepInfer 的副本数决策（ eplb_replicate ）和放置规划（ eplb_batch_greedy ）都是 TileLang kernel 在 NPU 上跑，全程不搬数据到 CPU。vllm-ascend 的 STAIR 在 CPU 子进程里跑 numpy，算法更精细（协方差感知、迁移约束）但 CPU 规划是串行瓶颈。借鉴方向：把排序 + 贪心放置的热点路径向量化到 NPU kernel。 3. 节点内 shuffle 三步重叠 DeepInfer 把搬运拆成「远端读（专用 stream）+ 卡内拷贝 + 本地补齐」三条并行路径，远端读和卡内拷贝用不同 stream 重叠。vllm-ascend 走 HIXL READ 思路一致，但拆分粒度更粗。借鉴方向：显式拆分搬运计划为远端读和卡内拷贝两条并行路径。 4. 六维度均衡指标 DeepInfer 的日志（ _log_rearrangement_metrics ）暴露 6 个维度，最终对外用 rank_balance = mean / peak_mean 和 logical_balance = mean / max 两个比值。比 vllm-ascend 的 mean_ratio / p95_ratio 更丰富—— peak_rank_load （极端值）和 peak_physical_expert_load （单卡单专家热点）能区分「某张卡太忙」还是「某个专家太热」。 5. Mega MoE 融合边界差异 vllm-ascend 已有 deepgemm_mega_moe.py ，基本框架与 DeepInfer 对齐。但对比源码，DeepInfer 融合更深的 5 个细节： gate 内嵌 EPLB 映射 ： bf16_mega_gate 直接接收 to_physical_map / logical_count ，gate kernel 内部完成 logical→physical 映射；vllm-ascend 在 gate 之后单独调 map_to_physical_for_ascend ，多一次 kernel launch norm + FP8 量化融合进 sym_buffer ： fused_norm_cast_kwargs 让 RMSNorm + per-token 量化直接输出到 SymmBuffer.x / x_sf ，零拷贝；vllm-ascend 单独做 npu_dynamic_mx_quant 再 copy SwiGLU 融合 topk 权重乘法 ： swiglu_forward_and_per_token_cast 接受 topk_weights ，激活和加权一次完成；vllm-ascend 的 SwiGLU 不带这个参数，路由权重拖到 combine 才乘 fast_math=True ：DeepInfer 启用了近似计算；vllm-ascend 没传 defer_epilogue=True ：DeepInfer 在 dispatch/combine 里推迟 epilogue，让通信与计算更早重叠；vllm-ascend 的 MC2 路径没有这个选项 5. 收束：优化的尽头是「系统观」 回头看这条主线： MoE 用稀疏换计算； EP 用通信换 batch 与显存； EPLB 用冗余和重排换均衡； DeepInfer 告诉我们：当这些机制都就位后，真正的差距在 系统级取舍 ——什么该融合、什么该分离、什么该异步、什么该用便宜的 SSD 换昂贵的 HBM。 对在 Ascend 上做推理的读者来说，好消息是地基（MC2、异步 EPLB、STAIR、HIXL）在 vllm-ascend 里已经在了；DeepInfer 提供的是一张 被生产流量验证过的「下一步该往哪走」的地图 。与其逐行抄代码，不如先把它的取舍逻辑想清楚，再在自己的硬件上量出收益。 愿大家都能在自己的集群上，把「最慢的那张卡」照顾得越来越好。 参考资料 MoE → EP → EPLB 代码课程（vllm 05caae03 / vllm-ascend 6e3299ab 固定基线，Qwen3.6-35B-A3B 单卡示例） 《Dive-into-EPLB》： https://senjlearning.space/1-Theory/4-AI-Stack/05-System4AI/Parallelism/Dive-into-EPLB DeepInfer 仓库： https://github.com/deepseek-ai/DeepInfer （README 与 doc/inference_deployment_qa.md ） DeepSeek V4.1 Flash 推理系统知乎博客： https://zhuanlan.zhihu.com/p/2095560295930508953 DeepSeek-V3 Technical Report（EPLB 与推理系统原始出处） 配套深挖篇：《DeepInfer 优化清单（源码证据版）》——逐模块源码核实的完整优化列表，含 EPLB 双实现对比（五个差异与三个迁移实验），单独成文发布（链接发布后补充） 《从 MoE 热点到专家负载均衡：DeepInfer 与 vLLM-Ascend 技术分享》： https://hualimin.github.io/deepinfer-eplb-share/ （源码仓库 https://github.com/hualimin/deepinfer-eplb-share ；源码比对固定 DeepInfer f894829c / vLLM-Ascend fork 61993b9e ）",
  "alias": "AIInfra 推理 "
 },
 {
  "title": "vLLM-Ascend MoE 通算融合数据流分析",
  "url": "/ai-infra/moe-fusion-dataflow.html",
  "date": "2026-12-15",
  "excerpt": "从 token 的通信路径出发，对照 AllGather、All2AllV、MC2、FusedMC2 和 MegaMoe 的数据流与选择条件。",
  "category": "AI Infra",
  "tags": [
   "AI Infra",
   "MoE",
   "vLLM-Ascend"
  ],
  "series": "MoE",
  "body": "通信方式与融合范围 看这五种方案时，我先问两个问题。一个 token 要发给哪些 rank？从路由、通信到专家计算，哪些步骤合在同一个算子里？下表按这两个问题对照代码。 概念 维度归属 代码枚举/标志 本质含义 核心代码位置 AllGather 通信原语层 MoECommType.ALLGATHER 所有 rank 先 AllGather 聚合全部 token，各 rank 只计算本地 expert 对应的 token 切片，最后 ReduceScatter 回去。通信与计算完全分离。 PrepareAndFinalizeWithAllGather TokenDispatcherWithAllGather All2All (All2AllV) 通信原语层 MoECommType.ALLTOALL 实际使用 AllToAllV （变长切分）：token 按 expert 归属 permute 后，经 dist.all_to_all_single 带 splits 参数（底层 HCCL alltoallv）精准点对点交换，每个 rank 只收自己 expert 的 token。通信与计算分离，前后各一次 AllToAllV。 PrepareAndFinalizeWithAll2All TokenDispatcherWithAll2AllV moe_utils.async_all_to_all MC2 通信原语 + 部分融合 MoECommType.MC2 使用 CANN 的 npu_moe_distribute_dispatch_v2 和 npu_moe_distribute_combine_v2 算子，将 routing + 通信 + mask 处理融合在一个 kernel 内。dispatch 和 combine 各一次调用，但 MLP 计算仍然独立执行。 TokenDispatcherWithMC2 PrepareAndFinalizeWithMC2 FusedMC2 (fused2mc2) 通算融合层 MoECommType.FUSED_MC2 在 MC2 通信基础上，进一步把 dispatch + GMM1 + activation + GMM2 + combine 融合为 单个 kernel 调用 ( dispatch_ffn_combine )。通信和计算不再可分离，全在一个 C++ op 内完成。 FusedMC2CommImpl.fused_experts() 调 torch.ops._C_ascend.dispatch_ffn_combine MegaMoe 极致通算融合层 use_cann_megamoe()=True (仍在 FUSED_MC2 内) CANN 顶层 MegaMoe 算子：在 dispatch_ffn_combine 基础上再融合 shared expert 计算、量化反量化、topk 权重处理等，一个算子完成路由专家 + 共享专家全部前向。 FusedMC2CommImpl._apply_cann_mega_moe() 调 self.mega_moe() 结论： 比较 AllGather 和 All2All 时，重点看数据发给谁。比较 MC2、FusedMC2 和 MegaMoe 时，重点看路由、通信、专家计算分别在哪一步完成。 融合层级演进 沿着下面的数据流，从通信和计算分开执行到多个步骤由同一算子完成，可以比较每种方案的启动次数和中间结果读写。 AllGather AG → 本地计算 → RS 3次大通信 计算完全独立 All2All Permute → A2Av → 计算 → A2Av → Unpermute 2次精准通信 计算完全独立 MC2 dispatch(路由+通信融合) → 计算 → combine(通信+权重融合) 2次融合通信算子 计算独立但通信已融合 FusedMC2 dispatch_ffn_combine 1个kernel: dispatch+GMM1+act+GMM2+combine 通算不可分 MegaMoe mega_moe 1个kernel: 上述全部 + shared expert + 量化 + topk 极致融合 通信原语层（通信与计算分离） 路由通信融合层 通算融合层 极致融合层（含共享专家） 宏观对比图 用更简洁的视角，从通信与计算的分离/融合程度、pipeline 阶段数两个角度，直观展示五种方案的本质差异。 图 A：阶段合并视角 — 从分散到单一 每种方案需要执行的独立阶段数逐渐减少。每个色块代表一次独立的 kernel launch 或通信操作。色块越少 = 融合越深 = 开销越低。 AllGather AllGather 路由排序 GMM1 Act GMM2 Unpermute ReduceScatter 7 阶段 All2All Permute AllToAllV 重排 GMM1 Act GMM2 Unpermute AllToAllV 合并 9 阶段 MC2 dispatch 路由+通信 GMM1 Act GMM2 combine 通信+加权 5 阶段 FusedMC2 dispatch_ffn_combine dispatch + GMM1 + Act + GMM2 + combine 1 阶段 MegaMoe mega_moe 上述全部 + shared expert + 量化 + topk加权 1 阶段 独立通信操作 独立计算操作 CANN 融合通信算子 通算全融合 kernel 极致融合 kernel 图 B：Rank 间交互视角 — token 怎么流动 简化的多 rank 视图，只看 token 的流动方向和范围，不看内部计算细节。 AllGather R0 token A R1 token B R2 token C R3 token D ↓ 全员聚合 ↓ 每个 Rank 都拿到 A+B+C+D ↓ 各自算本地 expert ↓ R0 结果 A R1 结果 B R2 结果 C R3 结果 D 通信量大：全员拿全部 token All2All R0 A→E0,E3 R1 B→E1,E2 R2 C→E0,E2 R3 D→E1,E3 ↔ 精准点对点交换 ↔ R0 收 E0 的 token R1 收 E1 的 token R2 收 E2 的 token R3 收 E3 的 token ↔ 结果送回 ↔ R0 结果 A R1 结果 B R2 结果 C R3 结果 D 通信精准：只传需要的 token MC2 R0 A+topk R1 B+topk R2 C+topk R3 D+topk ↓ CANN dispatch (路由+通信一体) ↓ R0 收到 E0 token R1 收到 E1 token R2 收到 E2 token R3 收到 E3 token ↓ 独立计算 GMM ↓ ↓ CANN combine (通信+加权一体) ↓ R0 结果 A R1 结果 B R2 结果 C R3 结果 D 通信算子自带路由，省 permute FusedMC2 R0 A+topk R1 B+topk R2 C+topk R3 D+topk ↓ 单 kernel: dispatch+计算+combine ↓ R0 结果 A R1 结果 B R2 结果 C R3 结果 D 中间结果不落 HBM，一个 op 搞定 MegaMoe R0 A+topk R1 B+topk R2 C+topk R3 D+topk ↓ 单 kernel: 全部+shared expert ↓ R0 结果 A (含 shared) R1 结果 B (含 shared) R2 结果 C (含 shared) R3 结果 D (含 shared) 连共享专家都在里面，上层不用再算 图 C：通信量 vs 融合度象限图 横轴=通算融合度（越右越融合），纵轴=通信效率（越高通信开销越小）。直观展示各方案的定位。 通信效率 ↑ AllGather All2All MC2 FusedMC2 MegaMoe 通算融合度 → All2All 通信效率高于 AllGather（精准交换 vs 全量聚合），但两者融合度都低。MC2 开始融合路由与通信。FusedMC2 和 MegaMoe 在融合度和通信效率上都达到最高，因为通信已完全内嵌在计算 kernel 中。 图 D：All2All vs All2AllV — 等分切分 vs 变长切分 All2AllV 是 All2All 的变长版本（V = variable splits）：每对 rank 之间的收发长度可以不同。MoE 的 token→expert 路由结果是动态不均匀的，所以 vllm-ascend 的 ALLTOALL 路径实际用的是 All2AllV。每个小方块代表一份 token。 All2All（等分切分） R0 →R0 →R1 R1 →R0 →R1 每对 rank 之间收发量固定相等。路由不均时必须 padding 补齐到最大长度，浪费带宽和显存。 All2AllV（变长切分）← vllm-ascend 实际使用 R0 →R0 →R1 R1 →R0 0（不发） →R1 收发长度由路由统计决定： histc(topk_ids) 算出 input_splits / output_splits，按需发送，可以为 0，无需 padding。 代码链路： TokenDispatcherWithAll2AllV._preprocess() 统计每 expert 的 token 数得到 splits → moe_utils.async_all_to_all() 调 dist.all_to_all_single(output_split_sizes, input_split_sizes) → HCCL alltoallv。splits 为 None 时才退化为等分 All2All。dispatch 和 combine 各走一次。 各方案数据流详解 以 4 个 EP rank（Rank 0-3）处理 token 为例，展示每种方案的完整数据流。绿色块=通信操作，紫色块=计算操作，橙色块=融合操作，蓝色块=CANN 单算子。 1. AllGather MoECommType.ALLGATHER | EP=1 或默认 fallback 每个 Rank ：本地 token (N_local) ↓ DP AllGather 聚合全部 token → N_global ↓ npu_moe_init_routing 按 topk_ids 排序 筛选本地 expert 范围 ↓ GMM1 (gate+up) → Activation → GMM2 (down) ↓ npu_moe_token_unpermute 按权重还原 token 顺序 ↓ DP ReduceScatter 各 rank 取回自己的 token ↓ 输出: N_local tokens 通信次数： 2次（AG + RS） 特点： 每个 rank 看到全部 token，但只计算本地 expert。 适用： EP=1, TP 并行, 或作为高 token 数时的 fallback。 prepare_finalize.py: PrepareAndFinalizeWithAllGather token_dispatcher.py: TokenDispatcherWithAllGather 2. All2All MoECommType.ALLTOALL | 高 token 数 fallback / LoRA 场景 每个 Rank ：本地 token + topk_ids ↓ npu_moe_token_permute 按 expert 排序 token 计算 input_splits/output_splits ↓ AllToAllV #1 发送：本地→各 rank 的 token 接收：各 rank→本地 expert 的 token ↓ npu_moe_init_routing_v2 按 local expert 重排 ↓ GMM1 → Activation → GMM2 只处理本地 expert 的 token ↓ npu_moe_token_unpermute 按 expert 还原 ↓ AllToAllV #2 发送：计算结果回到原 rank 接收：本地 token 的结果 ↓ npu_moe_token_unpermute 加权合并 topk 结果 ↓ 输出: N_local tokens 通信次数： 2次 AllToAllV 特点： 精准点对点交换，只传必要 token；有两次 permute/unpermute 开销。 适用： token 数超过 MC2 容量(512/rank)时 fallback；LoRA 场景必须用此方案。 token_dispatcher.py: TokenDispatcherWithAll2AllV prepare_finalize.py: PrepareAndFinalizeWithAll2All moe_utils.py: async_all_to_all (all_to_all_single + splits) 3. MC2 MoECommType.MC2 | EP>1 且 token≤512/rank 每个 Rank ：本地 token + topk_ids + mc2_mask ↓ Pad 到 DP 对齐长度 TP split 取本 rank 切片 ↓ npu_moe_distribute_dispatch_v2 CANN融合 routing + 通信 + mask → 一个 kernel 输出：expand_x (已按expert排好) ↓ GMM1 → Activation → GMM2 独立计算阶段 ↓ npu_moe_distribute_combine_v2 CANN融合 通信 + topk加权合并 → 一个 kernel 输出：还原后的本地 token ↓ AllGather (TP) → Unpad TP rank 间聚合 ↓ 输出: N_local tokens 通信次数： 2次 CANN 融合通信算子（dispatch+combine） 特点： routing 与通信在 kernel 内融合，省去 host-side permute；MLP 计算仍独立。 限制： 每 rank 最多 512 token（ _MC2_TOKENS_PER_RANK_LIMIT ）。 token_dispatcher.py: TokenDispatcherWithMC2 moe_comm_method.py: MC2CommImpl 4. FusedMC2 MoECommType.FUSED_MC2 | enable_fused_mc2=1, 非 MegaMoe 路径 每个 Rank ：本地 token + topk_ids + mc2_mask ↓ Pad → TP split 同 MC2 prepare ↓ torch.ops._C_ascend.dispatch_ffn_combine 单 kernel 全融合 ┌ dispatch (MC2通信+路由) ├ GMM1 (gate+up projection) ├ activation (swiglu等) ├ GMM2 (down projection) └ combine (MC2通信+topk加权) 全部在一个 C++ op 内完成 ↓ AllGather (TP) → Unpad ↓ 输出: N_local tokens 通信次数： 0次独立通信（MC2通信已融合在 kernel 内） 特点： dispatch+计算+combine 全在一个 C++ op 内，中间结果不落 HBM，大幅减少访存。 限制： 每 rank 最多 512 token；不支持 LoRA。 moe_comm_method.py: FusedMC2CommImpl.fused_experts() 调用 torch.ops._C_ascend.dispatch_ffn_combine 5. MegaMoe use_cann_megamoe()=True | A5/A3 硬件 + enable_fused_mc2=1 每个 Rank ：本地 token + topk_ids + topk_weights ↓ Pad → TP split 同 MC2 prepare ↓ self.mega_moe() CANN MegaMoe ┌ MC2 dispatch (通信+路由) ├ Routed GMM1 + activation + GMM2 ├ MC2 combine (通信+加权) ├ Shared Expert GMM1+act+GMM2 ├ topk 权重缩放(fold routed_scaling) ├ 量化/反量化(按需) └ 输出 = routed + shared 组合结果 一个 CANN 算子完成全部 ↓ AllGather (TP) → Unpad ↓ 输出: N_local tokens (已含 shared expert 结果) 通信次数： 0次独立通信（全在 MegaMoe 内） 特点： 终极融合——路由专家+共享专家+通信+量化+加权全在一个算子。上层无需再跑 shared expert forward。 条件： 需 CANN_MEGAMOE 硬件支持(A5/A3), EP≤64, 非 LoRA, enable_expert_parallel=True。 容量： 每 rank 最多 16384 token（ _MEGA_MOE_TOKENS_PER_RANK_LIMIT ）。 moe_comm_method.py: FusedMC2CommImpl._apply_cann_mega_moe() mega_moe_context.py: symm_buffer 管理 选择逻辑（代码中的自动决策） select_moe_comm_method() 函数根据硬件策略、并行配置、token 数量自动选择最优方案。决策优先级从高到低： 条件 选中方案 说明 EP=1 或 world_size=1 ALLGATHER 无专家并行时，只能 AllGather LoRA + EP ALLTOALL LoRA 无法 patch FusedMC2/mega_moe 的单 C++ op use_cann_megamoe()=True FUSED_MC2 (MegaMoe路径) 硬件支持 + enable_fused_mc2=1 + EP并行 + 非LoRA enable_fused_mc2=1 且 EP≤32 FUSED_MC2 (dispatch_ffn_combine路径) 非 MegaMoe 硬件时的 fused 路径 token≤512/rank 且 EP>1 MC2 标准 MC2 通信+独立计算 token>512/rank 或 EP ALLTOALL / ALLGATHER 超出 MC2 容量时回退到标准通信原语 三种硬件策略 (MoECommPolicy)： • CAPACITY_AND_EXPERT_DENSITY ：基于容量+专家密度选 MC2/ALLGATHER • FUSED_OR_CAPACITY ：优先 FUSED_MC2，否则 MC2，再否则 ALLTOALL • CAPACITY_AND_WORLD_SIZE ：基于容量+世界大小选 MC2/ALLTOALL/ALLGATHER 不同硬件 profile 预置不同策略，A5 倾向 MegaMoe，A3 倾向 FusedMC2/MC2。 总结对比 方案 kernel 数 通信次数 token 限制 通算融合 Shared Expert 核心优势 AllGather 3+ 2 (AG+RS) 无限制 无 独立计算 通用兼容，无 EP 要求 All2All(V) 5+ 2 (A2Av) 无限制 无 独立计算 变长精准通信，支持 LoRA MC2 3 2 (融合) 512/rank 路由+通信 独立计算 省 permute 开销，融合通信 FusedMC2 1 0 (内嵌) 512/rank 通算全融合 独立计算 单 kernel，中间结果不落 HBM MegaMoe 1 0 (内嵌) 16384/rank 极致融合 融合在内 含 shared expert，容量大32x",
  "alias": "AIInfra 推理 "
 },
 {
  "title": "三大抽样分布",
  "url": "/2023/08/09/三大抽样分布/",
  "date": "2023-08-09",
  "excerpt": "从标准正态变量出发，推导 χ²、F 和 t 分布的构造，辨认自由度与左右尾分位数。",
  "category": "概率论与数理统计",
  "tags": [
   "概率论与数理统计",
   "抽样分布"
  ],
  "body": "先看三个统计量的关系 同一个正态总体，估计均值和估计方差为什么会用到不同的分布？关键在于统计量如何构造，以及分母里哪些量也是随机的。以下所有自由度均取正整数，构造比值时要求分子、分母独立。 分布 如何构造 常见用途 χ² 独立标准正态变量的平方和 估计正态总体的方差 F 两个独立 χ² 变量分别除以自由度，再取比值 比较两个独立正态总体的方差 t 标准正态变量除以独立的标准化 χ² 变量的平方根 总体方差未知时估计正态总体的均值 χ² 分布与平方和 令 Z 1 , … , Z n Z_1,\\ldots,Z_n 相互独立，且都服从 N ( 0 , 1 ) N(0,1) 。平方后求和，得到自由度为 n 的卡方变量。 U = ∑ i = 1 n Z i 2 ∼ χ n 2 . U=\\sum_{i=1}^n Z_i^2\\sim\\chi^2_n. 概率密度 若 Gamma 分布用形状和速率参数表示，则 Z i 2 ∼ Gamma ⁡ ( 1 / 2 , 1 / 2 ) Z_i^2\\sim\\operatorname{Gamma}(1/2,1/2) 。相同速率的独立 Gamma 变量相加，形状参数相加，速率不变。因此 U ∼ Gamma ⁡ ( n / 2 , 1 / 2 ) U\\sim\\operatorname{Gamma}(n/2,1/2) ，密度为 f U ( u ) = u n / 2 − 1 e − u / 2 2 n / 2 Γ ( n / 2 ) , u > 0. f_U(u)=\\frac{u^{n/2-1}e^{-u/2}}{2^{n/2}\\Gamma(n/2)},\\qquad u>0. 从正态总体独立抽取 n 个样本，用样本均值计算样本方差时，少了一个自由度。此时 ( n − 1 ) S 2 / σ 2 ∼ χ n − 1 2 (n-1)S^2/\\sigma^2\\sim\\chi^2_{n-1} 。 分位数的方向 全文使用左侧累计概率。对 0 \u003c α \u003c 1 0\u003c\\alpha\u003c1 ，令 P ( U ≤ q ) = 1 − α P(U\\leq q)=1-\\alpha ，则 q q 是自由度 n 的卡方分布的 1 − α 1-\\alpha 分位数。查表时若表头标的是右尾概率，需要用 α \\alpha 查同一个点。 F 分布与两个方差的比值 取相互独立的 U ∼ χ m 2 U\\sim\\chi^2_m 和 V ∼ χ n 2 V\\sim\\chi^2_n 。先分别除以各自的自由度，再作比值。 F = U / m V / n ∼ F ( m , n ) . F=\\frac{U/m}{V/n}\\sim F(m,n). 第一项自由度对应分子，第二项对应分母。交换分子与分母得到 1 / F ∼ F ( n , m ) 1/F\\sim F(n,m) 。在两组独立正态样本的总体方差相等时，样本方差之比也具有这个形式。 F 分位数 定义 P ( F ≤ F 1 − α ( m , n ) ) = 1 − α P(F\\le F_{1-\\alpha}(m,n))=1-\\alpha 。例如两组样本量分别为 11 和 16，把第一组样本方差放在分子时，要查的两个自由度依次为 10 和 15。 t 分布与未知标准差 取标准正态变量 Z Z 和与它独立的 V ∼ χ n 2 V\\sim\\chi^2_n ，分母要对 V / n V/n 开平方 。 T = Z V / n ∼ t n . T=\\frac{Z}{\\sqrt{V/n}}\\sim t_n. 若样本来自正态总体且总体方差未知，用样本标准差 S 代替总体标准差。因为样本均值与样本方差独立，有 X ˉ − μ S / n ∼ t n − 1 . \\frac{\\bar X-\\mu}{S/\\sqrt n}\\sim t_{n-1}. t 分位数 若 T ∼ t n T\\sim t_n ，则 P ( T ≤ t 1 − α ( n ) ) = 1 − α P(T\\le t_{1-\\alpha}(n))=1-\\alpha 。构造双侧 95% 置信区间时，两端各留 2.5%，上界使用 0.975 分位数。 把三种分布串起来 把 t 变量平方，分子 Z 2 Z^2 服从自由度为 1 的卡方分布，分母为 V / n V/n 。因此 T 2 ∼ F ( 1 , n ) T^2\\sim F(1,n) 。 参考 Penn State · STAT 414 第 26 讲 和 NIST 卡方分布手册 。",
  "alias": "统计 概率统计 statistics 方差 样本 卡方 chi-square t分布 F分布"
 },
 {
  "title": "总体与样本",
  "url": "/2023/08/08/总体与样本/",
  "date": "2023-08-08",
  "excerpt": "用四条请求的延迟理解随机样本和观测值，再推导样本均值的方差，以及样本方差为什么除以 n − 1。",
  "category": "概率论与数理统计",
  "tags": [
   "概率论与数理统计",
   "抽样分布"
  ],
  "body": "总体、个体与样本 先确定研究对象 假设我想估计一台服务器某天所有请求的平均延迟。这里的 总体 是当天的全部请求， 个体 是其中一条请求，研究的指标是延迟。用随机变量 X X 表示一条随机请求的延迟，便可以用它的分布来描述总体。 抽样前和抽样后 抽样前不知道会取得哪些数值，用大写 X 1 , … , X n X_1,\\ldots,X_n 表示随机样本。观测后，拿到的是具体数值 x 1 , … , x n x_1,\\ldots,x_n 。样本量 n n 表示观测值的个数。 一次抽样 四条请求的延迟分别为 8、10、10、12 ms。样本均值是 10 ms。重新抽取四条，均值可能会变。所有可能样本对应的均值按其概率形成的分布，就是样本均值的抽样分布。 什么时候可以假设独立同分布 下面的推导使用简单随机样本模型。每个 X i X_i 都与总体变量 X X 同分布，且样本之间相互独立。有限总体中的有放回独立抽样满足这个条件。若改成不放回抽样，前一次抽取会影响后一次的选择，不能直接沿用全部结论。 统计量与抽样分布 统计量里能出现什么 只用样本和已知常数构成的函数 T ( X 1 , … , X n ) T(X_1,\\ldots,X_n) 称为统计量。样本均值是统计量。若总体均值 μ \\mu 未知， X ˉ − μ \\bar X-\\mu 就不能仅由样本算出。统计量是随机变量，把观测值代入后得到的是一个数。 样本均值与方差 单次观测 设总体有有限均值和方差。每个观测都满足 E ( X i ) = μ E(X_i)=\\mu 、 Var ⁡ ( X i ) = σ 2 \\operatorname{Var}(X_i)=\\sigma^2 。这里 σ \\sigma 是标准差。 为什么取平均能降低波动 把 n n 个样本加起来再除以 n n 。利用期望的线性性质可得 X ˉ = 1 n ∑ i = 1 n X i , E ( X ˉ ) = 1 n ∑ i = 1 n E ( X i ) = μ . \\bar X=\\frac1n\\sum_{i=1}^n X_i,\\qquad E(\\bar X)=\\frac1n\\sum_{i=1}^n E(X_i)=\\mu. 计算方差时，常数因子要平方。又因为各项独立，协方差为零，所以 Var ⁡ ( X ˉ ) = 1 n 2 ∑ i = 1 n Var ⁡ ( X i ) = σ 2 n . \\operatorname{Var}(\\bar X)=\\frac{1}{n^2}\\sum_{i=1}^n\\operatorname{Var}(X_i)=\\frac{\\sigma^2}{n}. 样本量增加到四倍，均值的标准差减到一半。若总体服从正态分布，还可以直接写出 X ˉ ∼ N ( μ , σ 2 / n ) \\bar X\\sim N(\\mu,\\sigma^2/n) 。 样本方差为什么除以 n − 1 当 n ≥ 2 n\\ge 2 时，用样本均值估计总体均值，离差之和必为零。知道前 n − 1 n-1 个离差，最后一个就确定了。把离差平方和展开，可以更直接地看到分母的来历。 S 2 = ∑ i = 1 n ( X i − X ˉ ) 2 n − 1 = ∑ i = 1 n X i 2 − n X ˉ 2 n − 1 . S^2=\\frac{\\sum_{i=1}^n(X_i-\\bar X)^2}{n-1}=\\frac{\\sum_{i=1}^n X_i^2-n\\bar X^2}{n-1}. 由 E ( Y 2 ) = Var ⁡ ( Y ) + [ E ( Y ) ] 2 E(Y^2)=\\operatorname{Var}(Y)+[E(Y)]^2 ，有 E ( X i 2 ) = σ 2 + μ 2 E(X_i^2)=\\sigma^2+\\mu^2 ，以及 E ( X ˉ 2 ) = σ 2 / n + μ 2 E(\\bar X^2)=\\sigma^2/n+\\mu^2 。代回上式 E ( S 2 ) = n ( σ 2 + μ 2 ) − n ( σ 2 / n + μ 2 ) n − 1 = σ 2 . E(S^2)=\\frac{n(\\sigma^2+\\mu^2)-n(\\sigma^2/n+\\mu^2)}{n-1}=\\sigma^2. 因此 S 2 S^2 是总体方差的无偏估计。回到四个延迟数据，离差平方和是 8，样本方差为 8 / 3 8/3 ms²，样本标准差约为 1.63 ms。 标准差与样本矩 样本标准差 S = S 2 S=\\sqrt{S^2} 与原始观测的单位一致。对正整数 k k ，样本的 k 阶原点矩和中心矩分别为 A k = 1 n ∑ i = 1 n X i k , B k = 1 n ∑ i = 1 n ( X i − X ˉ ) k . A_k=\\frac1n\\sum_{i=1}^n X_i^k,\\qquad B_k=\\frac1n\\sum_{i=1}^n(X_i-\\bar X)^k. 取 k = 2 k=2 时， B 2 B_2 的分母是 n n ，所以 S 2 = n B 2 / ( n − 1 ) S^2=nB_2/(n-1) 。计算时要看清需要的是样本二阶中心矩，还是总体方差的无偏估计。",
  "alias": "统计 概率统计 statistics 方差 样本 "
 },
 {
  "title": "视网膜中的视觉处理",
  "url": "/2023/08/06/视网膜中的视觉处理/",
  "date": "2023-08-06",
  "excerpt": "沿着视网膜、外侧膝状体和视觉皮层追踪视觉信息，结合四幅图理解视杆细胞、视锥细胞与中央凹。",
  "category": "视觉统计学习",
  "tags": [
   "视觉统计学习",
   "类脑视觉"
  ],
  "body": "视觉信息流 我研究类脑视觉时，常常从这张图开始。左侧画出了视觉信息从视网膜传向脑区的路径，右侧标注了对应的脑区位置。 视觉信息流图 图 1 · 视觉信息流图 沿着图中的主要通路，先看视网膜里的视锥细胞、视杆细胞和神经节细胞，再看外侧膝状体（LGN）。它是连接视网膜和初级视觉皮层（V1）的重要中继站。 视网膜中的信息处理 视网膜位于眼球内壁。光感受器把光刺激转换成电信号，信号经过视网膜内部的神经网络处理，最终由神经节细胞传出。 视网膜结构图 图 2 · 视网膜结构图 视锥细胞和视杆细胞 光线暗时，视杆细胞的敏感度较高。光线充足时，视锥细胞参与颜色和精细形状的辨别。按光谱敏感性，视锥细胞可分为对短、中、长波段较敏感的 S、M、L 三类。 光感受器细胞图 图 3 · 光感受器细胞图 沿水平方向离开中央凹，视锥细胞的密度迅速下降。视杆细胞在中央凹中心很少，向外逐渐增多，到达峰值后再下降。读图时要把两条曲线分开来看。 光感受器细胞分布图 图 4 · 光感受器细胞分布图 为什么眼睛需要移动 精细视觉集中在中央凹附近。阅读时，眼球不断改变注视点，把需要辨认的细节投到高分辨率区域。额叶眼区（FEF）、顶叶的 LIP 区和中脑上丘都参与眼动控制。 这也给类脑视觉留下一个问题。在计算资源有限时，能否先用较低分辨率决定看哪里，再把计算集中到局部细节上？",
  "alias": "视觉 视网膜 retinal vision "
 },
 {
  "title": "Python 数组操作与 NumPy 切片",
  "url": "/2023/08/04/数组操作/",
  "date": "2023-08-04",
  "excerpt": "用可运行的代码比较 enumerate、zip 和 product，观察切片、矩阵乘法、换轴与展平如何影响形状。",
  "category": "Python",
  "tags": [
   "Python",
   "NumPy"
  ],
  "body": "迭代与列表推导式 用循环收集元素 先建一个空列表，再把元素逐个放进去。变量名用 values，保留内置的 list() 函数。 values = [] for i in range(10): values.append(i) 用推导式过滤 values = [i for i in range(10)] evens = [i for i in range(100) if i % 2 == 0] 用 enumerate 同时取下标和值 遍历整数列表时，每次只取出一个整数。要同时拿到下标和值，用 enumerate 。下面把每个平方数映射回它的位置。 squares = [i**2 for i in range(100)] positions = {} for index, value in enumerate(squares): positions[value] = index assert positions[49] == 7 zip 让两个序列一一配对 pairs = list(zip(range(3), range(3))) # [(0, 0), (1, 1), (2, 2)] product 产生所有组合 from itertools import product pairs = list(product(range(3), range(3))) assert len(pairs) == 9 用切片控制范围和维度 整数索引取元素，切片保留列表 start:stop:step 包含起点、不包含终点。负下标从末尾数起，-1 对应最后一个元素。 values = list(range(100)) a = values[:10] # 0 到 9 b = values[10:] # 10 到 99 c = values[-10:] # 90 到 99 d = values[-1] # 99 e = values[-1:] # [99] f = values[-2:-1] # [98] g = values[::2] # 每隔一个取一个 h = values[::-1] # 逆序 NumPy 的轴什么时候会消失 import numpy as np a = np.arange(100).reshape(10, 10) b = a[2:3, 5:6] # [[25]]，形状 (1, 1) c = a[2, 5:6] # [25]，形状 (1,) d = a[2, 5] # 标量 25 e = a[:5, -5:] # 左上起取前五行的最后五列 assert b.shape == (1, 1) and c.shape == (1,) and d == 25 同一个数，三种形状 整数索引会去掉对应的轴，长度为 1 的切片会保留这个轴。后面还要做矩阵乘法时，先看一眼 shape 就能避免很多维度错误。 NumPy 数组生成与变形 按步长或点数生成数组 import numpy as np rng = np.random.default_rng(42) a = rng.standard_normal((2, 3, 4)) b = rng.integers(0, 10, size=(2, 3, 4)) c = np.arange(0, 10, 0.01) # 指定步长 d = np.linspace(0, 10, 100) # 指定点数，默认包含终点 矩阵乘法 x = np.arange(6).reshape(2, 3) y = np.arange(6).reshape(3, -1) z = x @ y assert z.shape == (2, 2) 重排、换轴与展平 a = np.linspace(0, 10, 100) b = a.reshape(1, 10, -1) # (1, 10, 10) c = b.transpose(1, 2, 0) # (10, 10, 1) d = c.flatten() # (100,) e = d.tolist() # Python 列表 assert len(e) == 100",
  "alias": "数组 Python numpy "
 },
 {
  "title": "Hello World",
  "url": "/2023/08/02/hello-world/",
  "date": "2023-08-02",
  "excerpt": "博客的第一篇文章。保留 Hexo 初始化时的快速入门与常用命令。",
  "category": "站点记录",
  "tags": [
   "Hexo"
  ],
  "body": "Welcome to Hexo ! This is your very first post. Check documentation for more info. If you get any problems when using Hexo, you can find the answer in troubleshooting or you can ask me on GitHub . Quick Start Create a new post $ hexo new \"My New Post\" More info: Writing Run server $ hexo server More info: Server Generate static files $ hexo generate More info: Generating Deploy to remote sites $ hexo deploy More info: Deployment",
  "alias": " "
 }
];
window.blogTopics = [
 {
  "name": "AI Infra",
  "alias": "AI Infra",
  "url": "/categories/ai-infra/",
  "qty": 6,
  "kind": "分类"
 },
 {
  "name": "概率统计",
  "alias": "概率论与数理统计",
  "url": "/categories/statistics/",
  "qty": 2,
  "kind": "分类"
 },
 {
  "name": "视觉统计学习",
  "alias": "视觉统计学习",
  "url": "/categories/vision/",
  "qty": 1,
  "kind": "分类"
 },
 {
  "name": "Python",
  "alias": "Python",
  "url": "/categories/python/",
  "qty": 1,
  "kind": "分类"
 },
 {
  "name": "站点记录",
  "alias": "站点记录",
  "url": "/categories/site/",
  "qty": 1,
  "kind": "分类"
 },
 {
  "name": "Triton",
  "alias": "Triton",
  "url": "/tags/Triton/",
  "qty": 4,
  "kind": "标签"
 },
 {
  "name": "GPU",
  "alias": "GPU",
  "url": "/tags/GPU/",
  "qty": 2,
  "kind": "标签"
 },
 {
  "name": "LeetGPU",
  "alias": "LeetGPU",
  "url": "/tags/LeetGPU/",
  "qty": 2,
  "kind": "标签"
 },
 {
  "name": "MoE",
  "alias": "MoE",
  "url": "/tags/MoE/",
  "qty": 2,
  "kind": "标签"
 },
 {
  "name": "EPLB",
  "alias": "EPLB",
  "url": "/tags/EPLB/",
  "qty": 1,
  "kind": "标签"
 },
 {
  "name": "DeepInfer",
  "alias": "DeepInfer",
  "url": "/tags/DeepInfer/",
  "qty": 1,
  "kind": "标签"
 },
 {
  "name": "vLLM-Ascend",
  "alias": "vLLM-Ascend",
  "url": "/tags/vLLM-Ascend/",
  "qty": 1,
  "kind": "标签"
 },
 {
  "name": "抽样分布",
  "alias": "抽样分布",
  "url": "/tags/抽样分布/",
  "qty": 2,
  "kind": "标签"
 },
 {
  "name": "类脑视觉",
  "alias": "类脑视觉",
  "url": "/tags/类脑视觉/",
  "qty": 1,
  "kind": "标签"
 },
 {
  "name": "NumPy",
  "alias": "NumPy",
  "url": "/tags/NumPy/",
  "qty": 1,
  "kind": "标签"
 },
 {
  "name": "Hexo",
  "alias": "Hexo",
  "url": "/tags/Hexo/",
  "qty": 1,
  "kind": "标签"
 }
];
