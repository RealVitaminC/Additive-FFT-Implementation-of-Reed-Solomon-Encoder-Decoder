from GF256 import GF256
import numpy as np
import random
import time

'''
constants that you can change to observe different cases
'''
# Parameters for Reed-Solomon code
N = 64  # number of encoded packets
K = 32   # number of original packets
L = 1024  # length of each packet (number of elements in GF(256))

'''
Build of G: 31744
L = 1       71120
L = 4       189248
L = 16      661760
L = 64      2551808
L = 256     10112000
L = 1024    40352768
'''

class ReedSolomon_Inverse:
    def __init__(self, n, k, l):
        """
        Initialize Reed-Solomon encoder
        :param n: number of encoded packets
        :param k: number of original packets
        :param l: length of each packet
        """
        if k > n:
            raise ValueError("k must be less than or equal to n")
        if n > 256:
            raise ValueError("In GF(256), n cannot exceed 256")
        
        self.n = n
        self.k = k
        self.l = l
        self.generator_matrix = self._create_generator_matrix()
    
    def _create_generator_matrix(self):
        """
        Create generator matrix G (same as before)
        """
        G = np.zeros((self.k, self.n), dtype=int)
        
        # First row is all 1's
        G[0] = [1] * self.n
        
        # Generate different α values
        alphas = list(range(1, self.n + 1))
        
        # Fill remaining rows
        for i in range(1, self.k):
            for j in range(self.n):
                # Calculate αj^i
                power = 1
                for _ in range(i):
                    power = GF256.multiply(power, alphas[j])
                G[i][j] = power
        
        return G
    
    def encode(self, message_packets):
        """
        Encode input message packets (same as before)
        """
        if len(message_packets) != self.k:
            raise ValueError(f"Number of input packets must be {self.k}")
        for packet in message_packets:
            if len(packet) != self.l:
                raise ValueError(f"Each packet must contain {self.l} elements")
        
        message_matrix = message_packets
        generator_matrix_t = [[self.generator_matrix[j][i] for j in range(self.k)] for i in range(self.n)]
        encoded_matrix = []

        for i in range(self.n):
            encoded_matrix.append([])
            for j in range(self.l):
                # Encoded(i, j)
                Eij = 0
                for k in range(self.k):
                    Eij = GF256.add(Eij, GF256.multiply(generator_matrix_t[i][k], message_matrix[k][j]))
                encoded_matrix[i].append(Eij)
        
        return encoded_matrix
    
    def _create_decoding_matrix(self, received_indices):
        """
        Create decoding matrix (sub-matrix of Generator)
        """
        decoding_matrix = []
        for r in range(self.k):
            row = []
            for c in range(self.k):
                # Take the column corresponding to the received index from Generator matrix
                # Note: Generator is K x N, so we take Generator[r][received_indices[c]]
                col_idx = received_indices[c]
                row.append(self.generator_matrix[r][col_idx])
            decoding_matrix.append(row)
        return decoding_matrix

    def _matrix_inverse(self, matrix):
        """
        [NEW] Calculate the inverse of a KxK matrix in GF(256) using Gauss-Jordan elimination.
        Complexity: O(K^3) - Independent of packet length L
        """
        n = len(matrix)
        # Create augmented matrix [A | I]
        # Copy matrix to avoid modifying input
        augmented = [row[:] + [0]*n for row in matrix]
        for i in range(n):
            augmented[i][n + i] = 1

        # Forward elimination
        for i in range(n):
            # 1. Find pivot (column i, starting from row i)
            pivot_row = i
            while pivot_row < n and augmented[pivot_row][i] == 0:
                pivot_row += 1
            
            if pivot_row == n:
                raise ValueError("Matrix is singular (not invertible)")
            
            # Swap rows if necessary
            if pivot_row != i:
                augmented[i], augmented[pivot_row] = augmented[pivot_row], augmented[i]

            # 2. Scale pivot row to make pivot equal to 1
            pivot = augmented[i][i]
            pivot_inv = GF256.multiplicative_inverse(pivot)
            
            # Optimization: Only start scaling from column i, elements before are 0
            for j in range(i, 2*n): 
                augmented[i][j] = GF256.multiply(augmented[i][j], pivot_inv)

            # 3. Eliminate other rows
            for row in range(n):
                if row != i:
                    factor = augmented[row][i]
                    if factor != 0: # Optimization: skip if already 0
                        # Subtract (scale * pivot_row) from current row
                        # In GF(2^8), subtraction is same as addition (XOR)
                        for col in range(i, 2*n): # Optimization: start from i
                            term = GF256.multiply(factor, augmented[i][col])
                            augmented[row][col] = GF256.add(augmented[row][col], term)

        # Extract inverse matrix (right half of augmented matrix)
        inverse = [row[n:] for row in augmented]
        return inverse

    def decode(self, received_packets, received_indices):
        """
        [OPTIMIZED] Decode using Pre-computed Matrix Inversion.
        Complexity: O(K^3 + K^2 * L)
        """
        if len(received_packets) != len(received_indices):
            raise ValueError("Number of received packets must match number of indices")
        
        num_received = len(received_packets)
        if num_received < self.k:
            raise ValueError(f"Need at least {self.k} packets, got {num_received}")
        
        # Truncate to first K packets if we have extra
        if num_received > self.k:
            print(f"Using first {self.k} packets out of {num_received}")
            received_packets = received_packets[:self.k]
            received_indices = received_indices[:self.k]

        # 1. Create decoding matrix (van der Monde sub-matrix) -> O(K^2)
        decoding_matrix = self._create_decoding_matrix(received_indices)
        
        try:
            # 2. Invert the decoding matrix -> O(K^3)
            # This is done ONLY ONCE, regardless of packet length L
            inverse_matrix = self._matrix_inverse(decoding_matrix)
            
            # 3. Multiply Inverse Matrix with Received Data -> O(K^2 * L)
            # Inverse is (K x K), Received Data is (K x L) -> Result is (K x L)
            # This restores the original message

            decoded_message = []

            for i in range(self.k):
                decoded_message.append([])
                for j in range(self.l):
                    # Encoded(i, j)
                    Eij = 0
                    for k in range(self.k):
                        Eij = GF256.add(Eij, GF256.multiply(inverse_matrix[i][k], received_packets[k][j]))
                    decoded_message[i].append(Eij)
            
            return decoded_message
            
        except ValueError as e:
            raise ValueError(f"Decoding failed: {str(e)}")

class ReedSolomon:
    def __init__(self, n, k, l):
        """
        Initialize Reed-Solomon encoder
        :param n: number of encoded packets
        :param k: number of original packets
        :param l: length of each packet
        """
        if k > n:
            raise ValueError("k must be less than or equal to n")
        if n > 256:
            raise ValueError("In GF(256), n cannot exceed 256")
        
        self.n = n
        self.k = k
        self.l = l
        self.generator_matrix = self._create_generator_matrix()
    
    def _create_generator_matrix(self):
        """
        Create generator matrix G
        G = [1    1      1     ...  1    ]
            [α1   α2     α3    ...  αn   ]
            [α1²  α2²    α3²   ...  αn²  ]
            [...  ...    ...   ...  ...  ]
            [α1^(k-1) α2^(k-1) α3^(k-1) ... αn^(k-1)]
        """
        G = np.zeros((self.k, self.n), dtype=int)
        
        # First row is all 1's
        G[0] = [1] * self.n
        
        # Generate different α values (here we simply use numbers from 1 to n as different α values)
        alphas = list(range(1, self.n + 1))
        
        # Fill remaining rows
        for i in range(1, self.k):
            for j in range(self.n):
                # Calculate αj^i
                power = 1
                for _ in range(i):
                    power = GF256.multiply(power, alphas[j])
                G[i][j] = power
        
        return G
    
    def encode(self, message_packets):
        """
        Encode input message packets
        :param message_packets: list of k packets, each packet is a list of l elements in GF(256)
        :return: n encoded packets, each packet is a list of l elements in GF(256)
        """
        if len(message_packets) != self.k:
            raise ValueError(f"Number of input packets must be {self.k}")
        for packet in message_packets:
            if len(packet) != self.l:
                raise ValueError(f"Each packet must contain {self.l} elements")
        
        # Convert message packets to k × l matrix
        message_matrix = message_packets
        
        # Transpose generator matrix to get n × k matrix
        generator_matrix_t = [[self.generator_matrix[j][i] for j in range(self.k)] for i in range(self.n)]
        
        # Use GF256.matrix_multiply to multiply transposed generator matrix with message matrix
        encoded_matrix = []

        for i in range(self.n):
            encoded_matrix.append([])
            for j in range(self.l):
                # Encoded(i, j)
                Eij = 0
                for k in range(self.k):
                    Eij = GF256.add(Eij, GF256.multiply(generator_matrix_t[i][k], message_matrix[k][j]))
                encoded_matrix[i].append(Eij)
                
        return encoded_matrix
    
    def _create_decoding_matrix(self, received_indices):
        """
        Create decoding matrix from received packets indices
        :param received_indices: indices of received packets
        :return: decoding matrix
        """
        if len(received_indices) != self.k:
            raise ValueError(f"Need exactly {self.k} packets for decoding")
        
        # Create matrix from corresponding columns of generator matrix
        decoding_matrix = np.zeros((self.k, self.k), dtype=int)
        for i in range(self.k):
            for j in range(self.k):
                decoding_matrix[i][j] = self.generator_matrix[i][received_indices[j]]
        return decoding_matrix

    def _gauss_elimination(self, matrix, vectors):
        """
        Solve linear system using Gauss elimination in GF(256)
        :param matrix: coefficient matrix
        :param vectors: list of constant vectors (one for each element in packet)
        :return: solution vectors
        """
        n = len(vectors[0])  # number of equations
        l = len(vectors)     # number of systems to solve (packet length)
        
        # Create augmented matrices (one for each element in packet)
        augmented = [np.zeros((n, n+1), dtype=int) for _ in range(l)]
        for i in range(n):
            for j in range(n):
                for s in range(l):
                    augmented[s][i][j] = matrix[i][j]
            for s in range(l):
                augmented[s][i][n] = vectors[s][i]

        # Forward elimination (perform on all systems simultaneously)
        for i in range(n):
            # Find pivot
            if augmented[0][i][i] == 0:  # Check first system (all systems have same coefficient matrix)
                for j in range(i+1, n):
                    if augmented[0][j][i] != 0:
                        for s in range(l):
                            augmented[s][i], augmented[s][j] = augmented[s][j].copy(), augmented[s][i].copy()
                        break
                else:
                    raise ValueError("Matrix is singular")

            # Make pivot 1
            pivot = augmented[0][i][i]  # Same for all systems
            pivot_inv = GF256.multiplicative_inverse(pivot)
            for j in range(i, n+1):
                for s in range(l):
                    augmented[s][i][j] = GF256.multiply(augmented[s][i][j], pivot_inv)

            # Eliminate column
            for j in range(n):
                if i != j:
                    factor = augmented[0][j][i]  # Same for all systems
                    for k in range(i, n+1):
                        for s in range(l):
                            product = GF256.multiply(factor, augmented[s][i][k])
                            augmented[s][j][k] = GF256.add(augmented[s][j][k], product)

        # Extract solutions
        solution = [[augmented[s][i][n] for i in range(n)] for s in range(l)]
        return solution

    def decode(self, received_packets, received_indices):
        """
        Decode received packets to recover original message
        :param received_packets: list of received packets, each packet is a list of l elements
        :param received_indices: indices of received packets in the original encoded sequence
        :return: decoded original message packets
        :raises ValueError: if received packets are fewer than k
        """
        if len(received_packets) != len(received_indices):
            raise ValueError("Number of received packets must match number of indices")
        
        num_received = len(received_packets)
        
        if num_received < self.k:
            raise ValueError(f"Cannot decode: received {num_received} packets, but need at least {self.k}")
        
        if num_received > self.k:
            print(f"Warning: received {num_received} packets, but only need {self.k}. Using first {self.k} packets.")
            received_packets = received_packets[:self.k]
            received_indices = received_indices[:self.k]

        # Create decoding matrix
        decoding_matrix = self._create_decoding_matrix(received_indices)
        
        # Transpose received packets for solving multiple systems
        received_vectors = [[packet[i] for packet in received_packets] for i in range(self.l)]
        
        # Solve linear system
        try:
            decoded_vectors = self._gauss_elimination(decoding_matrix, received_vectors)
            # Transpose back to packet format
            decoded_message = [[vec[i] for vec in decoded_vectors] for i in range(self.k)]
            return decoded_message
        except ValueError as e:
            raise ValueError(f"Decoding failed: {str(e)}")


if __name__ == "__main__":
    # Create Reed-Solomon encoder

    timestamp_s = time.perf_counter()

    rs = ReedSolomon(N, K, L)

    state_dict = GF256.get_states()
    state_dict['mul'] -= 32895
    print(state_dict)
    
    print(f"=== Reed-Solomon Code Configuration ===")
    # Print generator matrix
    print("Generator Matrix G:")
    print(rs.generator_matrix)
    print(f"Total packets (N): {N}")
    print(f"Original packets (K): {K}")
    print(f"Packet length (L): {L}")
    
    # Encoding example
    print("\n=== Encoding ===")
    # Create message packets (K packets, each with L elements)

    message = []
    for i in range(K):
        message.append([])
        for j in range(L):
            message[i].append(random.randint(0x00, 0xFF))
    
    encoded = rs.encode(message)
    print("Original packets:")
    for i, packet in enumerate(message):
        print(f"Packet {i}:", [hex(x) for x in packet])
    print("\nEncoded packets:")
    for i, packet in enumerate(encoded):
        print(f"Packet {i}:", [hex(x) for x in packet])

    # Decoding examples
    print("\n=== Decoding Examples ===")
    
    # 1. Using exactly k packets
    print("\n1. Using exactly k packets:")
    received_mask = [1]*K + [0]*(N-K)
    random.shuffle(received_mask)
    received_indices = []
    for i in range(N):
        if received_mask[i] == 1:  received_indices.append(i)
    print(received_indices)

    received_packets = [encoded[i] for i in received_indices]
    try:
        decoded = rs.decode(received_packets, received_indices)
        print("Decoded packets:")
        for i, packet in enumerate(decoded):
            print(f"Packet {i}:", [hex(x) for x in packet])
        print("Successful decoding:", message == decoded)
    except ValueError as e:
        print("Decoding failed:", str(e))

    state_dict = GF256.get_states()
    state_dict['mul'] -= 32895
    print(state_dict, state_dict['add'] + state_dict['mul'] + state_dict['exp'])

    timestamp_t = time.perf_counter()

    print(f"Algorithm timecost: {timestamp_t - timestamp_s}s")
    
'''
n = 0       0       ; 0
n = 4       0       ; 10
n = 8       24      ; 117
n = 16      336     ; 1015
n = 32      3360    ; 8235
n = 64      29760   ; 65785
n = 128     244984  ; 525987
n = 255     2040255 ; 4193540
'''