Shader "Custom/ProceduralOrange"
{
    Properties
    {
        _BaseColor ("Base Ripe Color", Color) = (1, 0.45, 0.02, 1)
        _BlemishColor ("Blemish / Scar Color", Color) = (0.28, 0.16, 0.06, 1)
        _DefectAmount ("Defect Severity", Range(0, 1)) = 0.0
        _Seed ("Random Pattern Seed", Float) = 0.0
        _Smoothness ("Base Smoothness", Range(0, 1)) = 0.55
        _DimpleScale ("Peel Dimple Scale", Float) = 180.0
    }

    SubShader
    {
        Tags { "RenderType"="Opaque" "RenderPipeline"="UniversalPipeline" }
        LOD 200

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode"="UniversalForward" }

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_instancing

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS : NORMAL;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float3 positionOS : TEXCOORD0;
                float3 normalWS : TEXCOORD1;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            UNITY_INSTANCING_BUFFER_START(UnityPerMaterial)
                UNITY_DEFINE_INSTANCED_PROP(float4, _BaseColor)
                UNITY_DEFINE_INSTANCED_PROP(float4, _BlemishColor)
                UNITY_DEFINE_INSTANCED_PROP(float, _DefectAmount)
                UNITY_DEFINE_INSTANCED_PROP(float, _Seed)
                UNITY_DEFINE_INSTANCED_PROP(float, _Smoothness)
                UNITY_DEFINE_INSTANCED_PROP(float, _DimpleScale)
            UNITY_INSTANCING_BUFFER_END(UnityPerMaterial)

            // Fast 3D procedural hash & value noise
            float hash31(float3 p)
            {
                p = frac(p * 0.1031);
                p += dot(p, p.yzx + 33.33);
                return frac((p.x + p.y) * p.z);
            }

            float noise3D(float3 p)
            {
                float3 i = floor(p);
                float3 f = frac(p);
                f = f * f * (3.0 - 2.0 * f);

                return lerp(
                    lerp(lerp(hash31(i + float3(0,0,0)), hash31(i + float3(1,0,0)), f.x),
                         lerp(hash31(i + float3(0,1,0)), hash31(i + float3(1,1,0)), f.x), f.y),
                    lerp(lerp(hash31(i + float3(0,0,1)), hash31(i + float3(1,0,1)), f.x),
                         lerp(hash31(i + float3(0,1,1)), hash31(i + float3(1,1,1)), f.x), f.y),
                    f.z);
            }

            Varyings vert(Attributes input)
            {
                Varyings output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_TRANSFER_INSTANCE_ID(input, output);

                output.positionCS = TransformObjectToHClip(input.positionOS.xyz);
                output.positionOS = input.positionOS.xyz;
                output.normalWS = TransformObjectToWorldNormal(input.normalOS);
                return output;
            }

            half4 frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_INSTANCE_ID(input);

                float4 baseCol = UNITY_ACCESS_INSTANCED_PROP(UnityPerMaterial, _BaseColor);
                float4 blemishCol = UNITY_ACCESS_INSTANCED_PROP(UnityPerMaterial, _BlemishColor);
                float defect = UNITY_ACCESS_INSTANCED_PROP(UnityPerMaterial, _DefectAmount);
                float seed = UNITY_ACCESS_INSTANCED_PROP(UnityPerMaterial, _Seed);
                float dimpleScale = UNITY_ACCESS_INSTANCED_PROP(UnityPerMaterial, _DimpleScale);

                float3 samplePos = input.positionOS * 8.0 + float3(seed, seed * 1.3, seed * 0.7);

                // Multi-octave noise for organic skin blemishes/scars
                float n = noise3D(samplePos) * 0.65 + noise3D(samplePos * 2.5) * 0.35;
                float threshold = 1.0 - (defect * 0.85);
                float blemishMask = smoothstep(threshold - 0.08, threshold + 0.08, n) * step(0.01, defect);

                // Micro-dimples for realistic citrus peel texture
                float dimples = noise3D(input.positionOS * dimpleScale);
                float3 albedo = lerp(baseCol.rgb * (0.9 + dimples * 0.15), blemishCol.rgb, blemishMask);

                // Basic URP main directional lighting
                Light mainLight = GetMainLight();
                float3 normal = normalize(input.normalWS);
                float ndotl = saturate(dot(normal, mainLight.direction));
                float3 lighting = mainLight.color * ndotl + SampleSH(normal);

                return half4(albedo * lighting, 1.0);
            }
            ENDHLSL
        }
    }
}
