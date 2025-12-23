from GF256 import GF256
import random
import time

s = [[1 for x in range(256)] for k in range(8)]        # 8*256
s_bar = [[1 for x in range(256)] for k in range(8)]    # 8*256

s_derivative = [1 for k in range(8)]
s_bar_derivative = [1 for k in range(8)]

B = [1 for i in range(256)]

s_bar_init_flg = False
s_derivative_flg = False
b_init_flg = False

def v(j:int) -> int:
    '''
    A group of basis under GF(256). Set to 2^j in this code.
    '''
    if 0 <= j <= 7:
        return 1 << j
    else:
        raise ValueError(f"Argument j={j} out of range [0, 7]")

def _s_bar_init() -> None:
    '''
    Init s_k(x) = x(x-v0)(x-v1)(x-v0-v1)(x-v2)... , and sbar_k(x) = s_k(x)/s_k(v_k),
    through iteration
    - s[0][x] = x
    - s[k][x] = s[k-1][x]*s[k-1][x-v(k-1)] \n
    '''
    global s
    global s_bar_init_flg
    if not s_bar_init_flg:  s_bar_init_flg = True
    else:                   return
    for k in range(8):
        for x in range(256):
            if k == 0:
                s[k][x] = x
            else:
                s[k][x] = GF256.multiply(s[k-1][x], s[k-1][GF256.subtract(x, v(k-1))])
        for x in range(256):
            s_bar[k][x] = GF256.divide(s[k][x], s[k][v(k)])

def FFT_on_X(k:int, d:list, offset:int) -> list:
    '''
    An additive FFT-like algorithm transfering coefficient set {di} of D(x) = d0X0(x)+d1X1(x)+... to its point set {D(w)|w in Vk+offset}. \n
    @param k:       Positive integer, stands for logarithm of transform size. Should satisfy k < 8. 
    @param d:       List of di, where all element should be in field GF(256). Only first 2^k element will be considered.
    @param offset:  Positive integer, An element in field GF(256). Only low 8 bits will be considered.
    @return:        A list of 2^k element, res[i] = D(wi) for wi = ith element in vector space Vk+offset.
    '''
    _s_bar_init()
    if k < 0 or k > 8:
        raise ValueError(f"Argument k={k} out of range [0, 7].")
    offset &= 0xFF
    while len(d) < (1<<k):
        d.append(0)
    return _FFT_Psi_0_0(k, d, offset)
    
def _FFT_Psi_0_0(k:int, d:list, offset:int) -> list: 
    '''
    Implementation of wrapper FFT_on_X. Return valur and all arguments are same as FFT_on_X.
    for v_i := 2^i, w_{j+2^(i+1)} = j2^(i+1)+offset.
    '''
    # delta[i][r][w] = Delta_i^r(w+offset)
    delta = [[[0 for w in range(1<<k)] for r in range(1<<k)] for i in range(k+1)]
    for r in range(0, 1 << k):
        delta[k][r][0] = d[r]   # Only Delta_k^r(0) will be considered in following recursion
    for i in range(k-1, -1, -1):
        for r in range(0, 1<<i):
            for j in range(0, 1 << (k-i-1)):
                # jth basis in Span(vi+1, vi+2, ..., vk-1)+offset is j2^(i+1) + offset
                w = GF256.add(j*(1<<(i+1)), offset)
                delta[i][r][j*(1<<(i+1))] = GF256.add(delta[i+1][r][j*(1<<(i+1))], GF256.multiply(s_bar[i][w], delta[i+1][r+(1<<i)][j*(1<<(i+1))]))
                delta[i][r][j*(1<<(i+1)) + (1<<i)] = GF256.add(delta[i][r][j*(1<<(i+1))], delta[i+1][r+(1<<i)][j*(1<<(i+1))])
    return delta[0][0]
    
def IFFT_on_X(k:int, delta:list, offset:int) -> list:
    '''
    An additive IFFT-like algorithm transfering point set {D(w)|w in Vk+offset} to its coefficient set {di} of D(x) = d0X0(x)+d1X1(x)+.... \n
    @param k:       Positive integer, stands for logarithm of transform size. Should satisfy k < 8. 
    @param delta:   List of {D(wi)}, where all element should be in field GF(256). Only first 2^k element will be considered.
    @param offset:  Positive integer, An element in field GF(256). Only low 8 bits will be considered.
    @return:        A list of 2^k element, res[i] = D(i) for all i in Vk+offset.
    '''
    _s_bar_init()
    if k < 0 or k > 8:
        raise ValueError(f"Argument k={k} out of range [0, 7].")
    offset &= 0xFF
    return _IFFT_Delta_0_0(k, delta, offset)

def _IFFT_Delta_0_0(k:int, delta_in:list, offset:int) -> list: 
    '''
    Implementation of wrapper IFFT_on_X. Return valur and all arguments are same as IFFT_on_X.
    for v_i := 2^i, w_{j+2^(i+1)} = j2^(i+1)+offset.
    '''
    # delta[i][r][w] = Delta_i^r(w+offset)
    delta = [[[0 for w in range(256)] for r in range(1<<k)] for i in range(k+1)]
    for w in range(0, 1 << k):
        delta[0][0][w] = delta_in[w]
    for i in range(0, k):
        for r in range(0, 1<<i):
            for j in range(0, 1<<(k-i-1)):
                w = GF256.add(j*(1<<(i+1)), offset)
                delta[i+1][r + (1<<i)][j*(1<<(i+1))] = GF256.add(delta[i][r][j*(1<<(i+1))], delta[i][r][j*(1<<(i+1)) + (1<<i)])
                delta[i+1][r][j*(1<<(i+1))] = GF256.add(delta[i][r][j*(1<<(i+1))], GF256.multiply(s_bar[i][w], delta[i+1][r + (1<<i)][j*(1<<(i+1))]))
    return [delta[k][r][0] for r in range(0, 1<<k)]

def _s_derivative_init():
    global s_derivative
    global s_bar_derivative
    global s_derivative_flg
    if s_derivative_flg:
        return
    s_derivative_flg = True
    _s_bar_init()

    for k in range(8):
        for i in range(1, 1 << k):
            s_derivative[k] = GF256.multiply(s_derivative[k], i)
        s_bar_derivative[k] = GF256.divide(s_derivative[k], s[k][v(k)])

def _B_init():
    global b_init_flg
    if b_init_flg:
        return
    b_init_flg = True
    _s_derivative_init()
    for i in range(256):
        Ii = []
        for j in range(8):
            if i & (1<<j) > 0: Ii.append(j)
        for j in Ii:
            B[i] = GF256.multiply(B[i], s_bar_derivative[j])

def _D_derivative(k:int, d:list) -> list:
    if k < 0 or k > 8:
        raise ValueError(f"Argument k={k} out of range [0, 7].")
    while len(d) < (1<<k):
        d.append(0)
    _B_init()
    return _D_derivative_kMultiplies(k, d)

def _D_derivative_kMultiplies(k:int, d:list ) -> list:
    d_d = [0 for i in range(1 << k)]
    for i in range(1<<k):
        d_d[i] = GF256.multiply(d[i], B[i])
    d_s = [0 for i in range(1 << k)]
    for j in range(1<<k):
        Ic = []
        for l in range(k):
            if j & (1<<l) == 0:  Ic.append(l)
        for l in Ic:
            d_s[j] = GF256.add(d_s[j], d_d[j + (1<<l)])
    d_derivative = [0 for j in range(1 << k)]
    for j in range(1 << k):
        d_derivative[j] = GF256.divide(d_s[j], B[j])
    return d_derivative

def _D_derivative_klogkMultiplies(k:int, d:list ) -> list:
    d_derivative = [0 for j in range(1<<k)]
    for j in range(1 << k):
        Ic = []
        for l in range(k):
            if j & (1<<l) == 0: Ic.append(l)
        for l in Ic:
            d_derivative[j] = GF256.add(d_derivative[j], GF256.multiply(s_bar_derivative[l], d[j + (1<<l)]))
    return d_derivative

def _fwht_xor(k:int, a: list, inverse: bool = False):
    a_copy = a[:]
    n = len(a_copy) 
    h = 1
    while h < n:
        i = 0
        while i < n:
            for j in range(h):
                u = a_copy[i + j]
                v = a_copy[i + j + h]
                a_copy[i + j] = u + v
                a_copy[i + j + h] = u - v
            i += h * 2
        h *= 2
    if inverse:
        for i in range(len(a_copy)):
            a_copy[i] = int(a_copy[i] / (1<<k))
    return a_copy

def _derive_ErrorLocator(logn:int, R:list) -> tuple[list, list]:
    while(len(R) < (1<<logn)):
        R.append(0)
    L = [GF256.log3(x) for x in range(1<<logn)]
    R_trans = _fwht_xor(logn, R, False)
    L_trans = _fwht_xor(logn, L, False)
    RL_trans = [(R_trans[w] * L_trans[w]) for w in range(1<<logn)]
    RL = _fwht_xor(logn, RL_trans, True)
    RL = [RL[i] % 0xFF for i in range(1<<logn)]

    PI = [0] * (1<<logn)
    PI_derivative = [0] * (1<<logn)
    for j in range(1 << logn):
        sum_exp = GF256.exp3(RL[j])
        if R[j] == 1: # in R
            PI_derivative[j] = sum_exp
        else: # not in R
            PI[j] = sum_exp

    return PI, PI_derivative

def ReedSolomon_Decode(logn:int, packet_list:list, erasure_masks:list) -> list:
    PI, PI_derivative = _derive_ErrorLocator(logn, erasure_masks)
    
    Phi = [0 for j in range(1 << logn)]
    for w in range(1 << logn):
        if erasure_masks[w] == 0: # not erasured
            Phi[w] = GF256.multiply(packet_list[w], PI[w])
    Phi_bar = IFFT_on_X(logn, Phi, 0)
    Phi_bar_derivative = _D_derivative(logn, Phi_bar)
    Phi_d = FFT_on_X(logn, Phi_bar_derivative, 0)
    res = [0 for j in range(1 << logn)]
    for j in range(1 << logn):
        if erasure_masks[j] == 0: # not erasured
            res[j] = packet_list[j]
        else:
            res[j] = GF256.divide(Phi_d[j], PI_derivative[j])
    return res

def _ReedSolomon_MaskEncode(logn:int, k:int, packet_list:list):
    if (logn > 8):
        raise ValueError("123")
    pseudo_message = [0 for j in range(1<<logn)]
    pseudo_masks = [0 for j in range(1<<logn)]
    for j in range(k):
        pseudo_message[j] = packet_list[j]
    for j in range(k, 1<<logn):
        pseudo_masks[j] = 1
    return ReedSolomon_Decode(logn, pseudo_message, pseudo_masks)
    
def ReedSolomon_Encode(logn:int, k:int, packet_list:list):
    if logn > 8:
        raise ValueError(f"n = 2^{logn} is larger than maximum n = 256 that GF(256) support.")
    if k >= (1<<logn):
        raise ValueError(f"Encode mechanism cannot work for k={k} >= 2^{logn}")
    log_packets_num = logn
    k_tmp = k-1 # k = 1<<l needs extension for 1<<(logn-l) - 1 times, while k = 1<<l + 1 only needs 1<<(logn-l-1) - 1
    while k_tmp > 0:
        k_tmp >>= 1
        log_packets_num -= 1
    log_packet_len = (logn - log_packets_num)
    basis_packet = ReedSolomon_Decode(log_packet_len, packet_list, [0]*k+[1]*((1<<log_packet_len) - k))
    if log_packets_num > 0:
        basis_packet_ifft = IFFT_on_X(log_packet_len, basis_packet, 0)
        
    
    code = basis_packet[:]
    for i in range(1, 1<<log_packets_num):
        code += FFT_on_X(log_packet_len, basis_packet_ifft, i * (1 << log_packet_len))
    return code
    

def ReedSolomon_EncodeMultiplePackets(logn:int, k:int, l:int, packet_list:list) -> list:
    '''
    For mechanism synchronization of Reedsolomon.py.
    
    :param logn: Logarithm of encoded length n. Should be 0 <= logn <= 8.
    :type logn: int
    :param k: Numbers of message packets. Should promise k < n.
    :type k: int
    :param l: Length of each packet. Unit = byte.
    :type l: int
    :param packet_list: List of lists with size k * l. packet_list[k][l] means lth byte of kth packet.
    :type packet_list: list
    '''

    if logn > 8:    raise ValueError(f"Invalid encoded size of packet: n = 2^{logn} out of domain GF256.")

    if len(packet_list) < k: raise ValueError(f"Invalid length of packet list: len(packet)={len(packet_list)} < k={k}")

    for i in range(k):
        if len(packet_list[i]) < l: raise ValueError(f"Invalid length of packet list: len(packet[{i}])={len(packet_list[i])} < l={l}")

    # packet_list_t[i] = set of ith byte in each packet 
    packet_list_t = [[packet_list[j][i] for j in range(k)] for i in range(l)]

    encoded_matrix_t = [ReedSolomon_Encode(logn, k, packet_list_t[i]) for i in range(l)]

    return [[encoded_matrix_t[j][i] for j in range(l)] for i in range(1<<logn)]

def ReedSolomon_DecodeMultiplePackets(logn:int, k:int, l:int, packet_list:list, erasure_masks:list) -> list:

    if logn > 8:    raise ValueError(f"Invalid encoded size of packet: n = 2^{logn} out of domain GF256.")

    if len(packet_list) < (1<<logn): raise ValueError(f"Invalid length of packet list: len(packet)={len(packet_list)} < n={1<<logn}")

    for i in range(1<<logn):
        if len(packet_list[i]) < l: raise ValueError(f"Invalid length of packet list: len(packet[{i}])={len(packet_list[i])} < l={l}")
    
    received_matrix_t = [[packet_list[j][i] for j in range(1<<logn)] for i in range(l)]

    decoded_matrix = [ReedSolomon_Decode(logn, received_matrix_t[i], erasure_masks) for i in range(l)]

    return [[decoded_matrix[j][i] for j in range(l)] for i in range(k)]
    

    


if __name__ == '__main__':

    logN = 3
    N = 1 << logN

    K = int((N-1)/2)

    L = 4

    state_dict_before_init = GF256.get_states()

    timestamp_s = time.perf_counter()

    print("========== Arguments ==========")
    print(f"N = {N}, k = {K}, L = {L}")

    print("========== Constants Initializing ==========")
    _B_init()

    state_dict_init = GF256.get_states()
    state_dict_init['add'] -= state_dict_before_init['add']
    state_dict_init['mul'] -= state_dict_before_init['mul']
    state_dict_init['exp'] -= state_dict_before_init['exp']

    total_operations = state_dict_init['add'] + state_dict_init['mul'] + state_dict_init['exp']

    print(f"Field operation count: {state_dict_init}, total operations = {total_operations}")

    multiple_packet = []
    for i in range(K):
        multiple_packet.append([])
        for j in range(L):
            multiple_packet[i].append(random.randint(0x00, 0xFF))

    print("========== Message ==========")
    for i in range(K):
        print(f"Packet #{i}: [", end="")
        for j in range(L):
            print("0x%02x"%(multiple_packet[i][j]), end="")
            print("]") if j == L-1 else print(end = ", ")

    multiple_packet_code = ReedSolomon_EncodeMultiplePackets(logN, K, L, multiple_packet)

    print("========== Codeword ==========")
    for i in range(N):
        print(f"Packet #{i}: [", end="")
        for j in range(L):
            print("0x%02x"%(multiple_packet_code[i][j]), end="")
            print("]") if j == L-1 else print(end = ", ")

    decode_mask = [0]*K + [1]*(N-K)

    random.shuffle(decode_mask)

    decode_mask_display = []
    for i in range(N):
        if decode_mask[i] == 1: decode_mask_display.append(i)

    print("========== Erasured Bytes ==========")
    print(decode_mask_display)

    multiple_packet_recovered = ReedSolomon_DecodeMultiplePackets(logN, K, L, multiple_packet_code, decode_mask)

    print("========== Recovered Packets ==========")
    for i in range(K):
        print(f"Packet #{i}: [", end="")
        for j in range(L):
            print("0x%02x"%(multiple_packet_code[i][j]), end="")
            print("]") if j == L-1 else print(end = ", ")

    print(f"Recovery Situation: {multiple_packet_recovered == multiple_packet}")

    print("========== Runtime Statistics ==========")

    state_dict = GF256.get_states()
    state_dict['add'] -= state_dict_init['add'] + state_dict_before_init['add']
    state_dict['mul'] -= state_dict_init['mul'] + state_dict_before_init['mul']
    state_dict['exp'] -= state_dict_init['exp'] + state_dict_before_init['exp']

    total_operations = state_dict['add'] + state_dict['mul'] + state_dict['exp']

    print(f"Field operations without starting: {state_dict}, total operations = {total_operations}")

    timestamp_t = time.perf_counter()

    print(f"Algorithm timecost: {timestamp_t - timestamp_s}s")

'''
n = 0   6911
n = 4   6972
n = 8   7147
n = 16  7523
n = 32  8415
n = 64  10479
n = 128 15167
n = 256 25663
'''

'''
n = 64, k = 32
L = 1       10479
L = 4       21183
L = 16      63999
L = 64      235263
L = 256     920319
L = 1024    3660543
'''



