default rel
section .text

global axpy_f32
global dot_f32

axpy_f32:
    vshufps     xmm1, xmm0, xmm0, 0
    vinsertf128 ymm1, ymm1, xmm1, 1
    mov         rcx, rdx
    shr         rcx, 3
    jz          .tail
.loop8:
    vmovups     ymm2, [rsi]
    vfmadd213ps ymm2, ymm1, [rdi]
    vmovups     [rdi], ymm2
    add         rsi, 32
    add         rdi, 32
    dec         rcx
    jnz         .loop8
.tail:
    and         rdx, 7
    jz          .done
.loop1:
    vmovss      xmm2, [rsi]
    vfmadd213ss xmm2, xmm0, [rdi]
    vmovss      [rdi], xmm2
    add         rsi, 4
    add         rdi, 4
    dec         rdx
    jnz         .loop1
.done:
    vzeroupper
    ret

dot_f32:
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    mov         rcx, rdx
    shr         rcx, 5
    jz          .l8prep
.loop32:
    vmovups     ymm4, [rdi]
    vmovups     ymm5, [rdi+32]
    vmovups     ymm6, [rdi+64]
    vmovups     ymm7, [rdi+96]
    vfmadd231ps ymm0, ymm4, [rsi]
    vfmadd231ps ymm1, ymm5, [rsi+32]
    vfmadd231ps ymm2, ymm6, [rsi+64]
    vfmadd231ps ymm3, ymm7, [rsi+96]
    add         rdi, 128
    add         rsi, 128
    dec         rcx
    jnz         .loop32
.l8prep:
    mov         rcx, rdx
    and         rcx, 31
    shr         rcx, 3
    jz          .reduce
.loop8:
    vmovups     ymm4, [rdi]
    vfmadd231ps ymm0, ymm4, [rsi]
    add         rdi, 32
    add         rsi, 32
    dec         rcx
    jnz         .loop8
.reduce:
    vaddps      ymm0, ymm0, ymm1
    vaddps      ymm2, ymm2, ymm3
    vaddps      ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    and         rdx, 7
    jz          .done
.loop1:
    vmovss      xmm1, [rdi]
    vfmadd231ss xmm0, xmm1, [rsi]
    add         rdi, 4
    add         rsi, 4
    dec         rdx
    jnz         .loop1
.done:
    vzeroupper
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
