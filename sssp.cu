#include <stdio.h>
#include <iostream>
#include <vector>
#include <cuda.h>
#include <limits.h>

using namespace std;

__global__ void sssp(int len, int *node_ptr, int *out_nb,
                     int *weights, int *dist)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;

    if(v >= len)
        return;

    int a = node_ptr[v];
    int b = node_ptr[v + 1];
	
	if(dist[v] == INT_MAX)
        return;

    for(int i = a; i < b; i++) {
        int u = out_nb[i];

        atomicMin(&dist[u], dist[v] + weights[i]);
    }
}

int main(){
	vector<int> node_ptr;
	vector<int> out_nb;
    	vector<int> weights;

    int n;
    int len;

    cin >> len;

    while(true){
        cin >> n;

        if(n == -1){
            break;
        }

        node_ptr.push_back(n);
    }

    while(true){
        cin >> n;

        if(n == -1){
            break;
        }

        out_nb.push_back(n);
    }

    while(true){
        cin >> n;

        if(n == -1){
            break;
        }

        weights.push_back(n);
    }

    int src;
    cin >> src;

    vector<int> dist(len,INT_MAX);
    dist[src] = 0;
	int * d_node_ptr;
	int * d_out_nb;
	int * d_dist;
	int * d_weights;
	cudaMalloc(&d_node_ptr, node_ptr.size() * sizeof(int));
	cudaMalloc(&d_out_nb, out_nb.size() * sizeof(int));
    	cudaMalloc(&d_dist, len * sizeof(int));
	cudaMalloc(&d_weights,weights.size()*sizeof(int));

	cudaMemcpy(d_node_ptr,&node_ptr[0],node_ptr.size()*sizeof(int),cudaMemcpyHostToDevice);
	cudaMemcpy(d_out_nb,&out_nb[0],out_nb.size()*sizeof(int),cudaMemcpyHostToDevice);
	cudaMemcpy(d_dist,&dist[0],dist.size()*sizeof(int),cudaMemcpyHostToDevice);
	cudaMemcpy(d_weights,&weights[0],weights.size()*sizeof(int),cudaMemcpyHostToDevice);

	for(int i = 0; i < len - 1; i++) {
    		sssp<<<1, len>>>(len, d_node_ptr, d_out_nb,
                d_weights, d_dist);

 	   cudaDeviceSynchronize();
	}
	
	cudaMemcpy(dist.data(), d_dist,
               len * sizeof(int),
               cudaMemcpyDeviceToHost);

    	for(int i = 0; i < len; i++){
        	
		cout << dist[i] << " ";
	}
    	cout << endl;

    	cudaFree(d_node_ptr);
   	cudaFree(d_out_nb);
    	cudaFree(d_weights);
    	cudaFree(d_dist);

}
